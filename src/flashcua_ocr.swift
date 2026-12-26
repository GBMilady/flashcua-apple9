// FlashCUA-Apple9 — Zero-GPU Optical Text Grounder (Probe 69)
//
// Ring-0 DTrace FBT verified on Apple M3 Pro (T6030):
//   - VNRecognizeTextRequest Rev 3 (.fast, usesLanguageCorrection=false):
//       EXACT 0 AGXG15S GPU calls, 0 H11ANEIn ANE calls, pure CPU + MSR17 (~15-28 ms @ 1080p).
//   - VNRecognizeTextRequest Rev 3 (.accurate):
//       0 AGXG15S GPU calls, H15 ANE offload for tiny/low-contrast zoomed text.
//
// Fuses clickable OCR bounding boxes directly into LiveAXGrounder's UI["label"@(X,Y)]
// map whenever AXUIElement returns a sparse/empty tree (Electron, WebGL/canvas, games,
// remote desktop, --display mode), during foveated «zoom!...», or on stalled steps.

import Foundation
import CoreGraphics
import CoreVideo
import Vision

enum OcrMode: String {
    case off
    case auto
    case always
    case accurate

    static func parse(_ raw: String?) -> OcrMode {
        guard let s = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(), !s.isEmpty else {
            return .auto
        }
        switch s {
        case "off", "none", "0", "false": return .off
        case "auto":                      return .auto
        case "always", "on", "1", "true": return .always
        case "accurate", "ane":           return .accurate
        default:                          return .auto
        }
    }
}

struct OcrObservation {
    let text: String
    let x: Int          // 0..999 top-left normalized center X
    let y: Int          // 0..999 top-left normalized center Y
    let rect: CGRect    // 0..999 top-left normalized box
    let confidence: Float
}

struct OcrScanResult {
    let items: [OcrObservation]
    let lines: [String]
    let elapsedMs: Double
    let usedAccurate: Bool
    let fromCache: Bool
}

final class LiveOCRGrounder {
    private let cacheLock = NSLock()
    private var cachedKey: String = ""
    private var cachedResult: OcrScanResult?

    /// Split a multi-control horizontal OCR line (e.g. "[RUN PIPELINE]   [SAVE CHECKPOINT]   [EXPORT JSON]"
    /// or "File   Edit   View" or "OK | Cancel") into per-segment substrings so each button gets its own
    /// exact clickable center via VNRecognizedText.boundingBox(for:)!
    static func segmentRanges(in text: String) -> [Range<String.Index>] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }

        // 1. If the line has >=2 bracketed controls like "[A]  [B]", extract each bracketed span cleanly.
        if let regex = try? NSRegularExpression(pattern: "\\[[^\\[\\]]{1,32}\\]"),
           let fullNSRange = Optional(NSRange(text.startIndex..<text.endIndex, in: text)) {
            let matches = regex.matches(in: text, range: fullNSRange)
            if matches.count >= 2 {
                var out: [Range<String.Index>] = []
                for m in matches {
                    if let r = Range(m.range, in: text) { out.append(r) }
                }
                if !out.isEmpty { return out }
            }
        }

        // 2. Otherwise split on multi-space (>=2 spaces), tabs, or pipe/bullet separators (" | ", " • ").
        if let sepRegex = try? NSRegularExpression(pattern: "(?:[ \\t]{2,}|\\s*[|•·]\\s*)") {
            let fullNSRange = NSRange(text.startIndex..<text.endIndex, in: text)
            let seps = sepRegex.matches(in: text, range: fullNSRange)
            if !seps.isEmpty {
                var out: [Range<String.Index>] = []
                var cursor = text.startIndex
                for s in seps {
                    guard let sr = Range(s.range, in: text) else { continue }
                    if cursor < sr.lowerBound {
                        let sub = text[cursor..<sr.lowerBound]
                        let clean = sub.trimmingCharacters(in: .whitespacesAndNewlines)
                        if !clean.isEmpty, let inner = text.range(of: clean, range: cursor..<sr.lowerBound) {
                            out.append(inner)
                        }
                    }
                    cursor = sr.upperBound
                }
                if cursor < text.endIndex {
                    let sub = text[cursor..<text.endIndex]
                    let clean = sub.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !clean.isEmpty, let inner = text.range(of: clean, range: cursor..<text.endIndex) {
                        out.append(inner)
                    }
                }
                if out.count >= 2 { return out }
            }
        }

        if let r = text.range(of: trimmed) {
            return [r]
        }
        return [text.startIndex..<text.endIndex]
    }

    /// Convert a Vision normalized bottom-left CGRect (0..1) into FlashCUA top-left 0..999 coordinates.
    /// Note: VNRecognizedTextObservation.boundingBox is always normalized within the request's
    /// regionOfInterest when regionOfInterest is set (verified empirically on macOS 14).
    static func visionBoxToFlashCUA(_ vBox: CGRect) -> (x: Int, y: Int, rect: CGRect) {
        let tlX = min(1.0, max(0.0, Double(vBox.minX)))
        let tlY = min(1.0, max(0.0, 1.0 - Double(vBox.maxY)))
        let w = min(1.0 - tlX, max(0.0, Double(vBox.width)))
        let h = min(1.0 - tlY, max(0.0, Double(vBox.height)))
        let cx = tlX + w * 0.5
        let cy = tlY + h * 0.5
        let nx = Int(min(999, max(0, (cx * 999.0).rounded())))
        let ny = Int(min(999, max(0, (cy * 999.0).rounded())))
        let nRect = CGRect(x: tlX * 999.0, y: tlY * 999.0, width: w * 999.0, height: h * 999.0)
        return (nx, ny, nRect)
    }

    /// Convert a FlashCUA top-left 0..999 zoomNormRect into Vision's bottom-left 0..1 regionOfInterest.
    static func flashCUARectToVisionROI(_ z: CGRect) -> CGRect {
        let x = min(1.0, max(0.0, Double(z.minX) / 999.0))
        let yTop = min(1.0, max(0.0, Double(z.minY) / 999.0))
        let w = min(1.0 - x, max(0.01, Double(z.width) / 999.0))
        let h = min(1.0 - yTop, max(0.01, Double(z.height) / 999.0))
        let yBot = max(0.0, 1.0 - (yTop + h))
        return CGRect(x: x, y: yBot, width: w, height: h)
    }

    func scan(pixelBuffer: CVPixelBuffer,
              frameSeq: Int = 0,
              zoomNormRect: CGRect? = nil,
              accurate: Bool = false,
              autoEscalateOnEmpty: Bool = false) -> OcrScanResult {
        let zKey: String = {
            guard let z = zoomNormRect else { return "full" }
            return "\(Int(z.minX)),\(Int(z.minY)),\(Int(z.width)),\(Int(z.height))"
        }()
        let key = "\(frameSeq)|\(zKey)|\(accurate ? 1 : 0)"
        if frameSeq > 0 {
            cacheLock.lock()
            if cachedKey == key, let hit = cachedResult {
                cacheLock.unlock()
                return OcrScanResult(items: hit.items, lines: hit.lines, elapsedMs: 0.0, usedAccurate: hit.usedAccurate, fromCache: true)
            }
            cacheLock.unlock()
        }

        let t0 = CFAbsoluteTimeGetCurrent()
        var usedAcc = accurate
        var result = runVision(pixelBuffer: pixelBuffer, zoomNormRect: zoomNormRect, accurate: accurate)
        // Optional H15 ANE accurate escalation ONLY when fast returns 0 hits (e.g. tiny zoomed font) — still 0% GPU!
        if !accurate && autoEscalateOnEmpty && result.items.isEmpty {
            usedAcc = true
            result = runVision(pixelBuffer: pixelBuffer, zoomNormRect: zoomNormRect, accurate: true)
        }
        let elapsedMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
        let final = OcrScanResult(items: result.items, lines: result.lines, elapsedMs: elapsedMs, usedAccurate: usedAcc, fromCache: false)

        if frameSeq > 0 {
            cacheLock.lock()
            cachedKey = key
            cachedResult = final
            cacheLock.unlock()
        }
        return final
    }

    private func runVision(pixelBuffer: CVPixelBuffer,
                           zoomNormRect: CGRect?,
                           accurate: Bool) -> (items: [OcrObservation], lines: [String]) {
        let req = VNRecognizeTextRequest()
        req.revision = VNRecognizeTextRequestRevision3
        // Ring-0 proven: .fast + usesLanguageCorrection=false -> 0 AGXG15S GPU, 0 H11ANEIn ANE (~15-28 ms)!
        // .accurate -> 0 AGXG15S GPU, H15 ANE!
        req.recognitionLevel = accurate ? .accurate : .fast
        req.usesLanguageCorrection = false
        req.minimumTextHeight = zoomNormRect != nil ? 0.015 : 0.010
        req.recognitionLanguages = ["en-US"]
        if let z = zoomNormRect {
            req.regionOfInterest = LiveOCRGrounder.flashCUARectToVisionROI(z)
        }

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: .up, options: [:])
        do {
            try handler.perform([req])
        } catch {
            return ([], [])
        }
        guard let obsList = req.results, !obsList.isEmpty else { return ([], []) }

        var items: [OcrObservation] = []
        var lines: [String] = []
        for obs in obsList {
            guard let cand = obs.topCandidates(1).first else { continue }
            let rawLine = cand.string.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !rawLine.isEmpty else { continue }
            lines.append(rawLine)

            let segs = LiveOCRGrounder.segmentRanges(in: cand.string)
            if segs.count >= 2 {
                for r in segs {
                    let subText = String(cand.string[r]).trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !subText.isEmpty else { continue }
                    let vBox: CGRect
                    if let rectObs = try? cand.boundingBox(for: r) {
                        vBox = rectObs.boundingBox
                    } else {
                        vBox = obs.boundingBox
                    }
                    let mapped = LiveOCRGrounder.visionBoxToFlashCUA(vBox)
                    items.append(OcrObservation(text: subText, x: mapped.x, y: mapped.y, rect: mapped.rect, confidence: cand.confidence))
                }
            } else {
                let mapped = LiveOCRGrounder.visionBoxToFlashCUA(obs.boundingBox)
                items.append(OcrObservation(text: rawLine, x: mapped.x, y: mapped.y, rect: mapped.rect, confidence: cand.confidence))
            }
        }
        return (items, lines)
    }

    /// Merge non-overlapping OCR observations into a LiveAXGrounder.SnapshotResult without losing
    /// authoritative AX controls or blowing the 320-char UI[...] prompt budget.
    static func fuse(ax: LiveAXGrounder.SnapshotResult,
                     ocr: OcrScanResult,
                     taskHint: String,
                     maxItems: Int = 18) -> (snapshot: LiveAXGrounder.SnapshotResult, addedCount: Int) {
        guard !ocr.items.isEmpty else { return (ax, 0) }
        let taskTerms = LiveAXGrounder.extractTaskTerms(taskHint)

        struct Cand {
            let isAx: Bool
            let score: Int
            let order: Int
            let entry: String
            let target: LiveAXGrounder.LabelTarget
        }

        var cands: [Cand] = []
        var seenEntries: Set<String> = []
        var existingTargets: [LiveAXGrounder.LabelTarget] = []

        // 1. Keep authoritative AX targets first (higher base priority so AX controls never get evicted by noise).
        for (idx, t) in ax.coordsToLabel.enumerated() {
            let entry = "\"\(t.label)\"@(\(t.x),\(t.y))"
            seenEntries.insert(entry)
            existingTargets.append(t)
            let low = t.label.lowercased()
            var score = 10
            for term in taskTerms {
                if low == term { score += 12 }
                else if term.count >= 2 && low.contains(term) { score += 6 }
            }
            cands.append(Cand(isAx: true, score: score, order: idx, entry: entry, target: t))
        }

        // 2. Append deduplicated OCR observations that are NOT already covered by an AX control!
        var added = 0
        for (idx, o) in ocr.items.enumerated() {
            let clean = o.text
                .replacingOccurrences(of: "\n", with: " ")
                .replacingOccurrences(of: "\"", with: "'")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !clean.isEmpty else { continue }
            // Strip surrounding brackets like "[RUN PIPELINE]" -> keep clean readable label up to 26 chars
            let clipped = clean.count > 26 ? String(clean.prefix(26)) : clean
            let low = clipped.lowercased()
            let pt = CGPoint(x: Double(o.x), y: Double(o.y))

            // Spatial + semantic dedup against existing AX targets
            let overlapsAx = existingTargets.contains { axT in
                if axT.rect.insetBy(dx: -8.0, dy: -8.0).contains(pt) {
                    let axLow = axT.label.lowercased()
                    if axLow == low || axLow.contains(low) || low.contains(axLow) { return true }
                    // Also skip if center is practically identical (<12 norm units)
                    if hypot(Double(axT.x - o.x), Double(axT.y - o.y)) < 12.0 { return true }
                }
                return false
            }
            if overlapsAx { continue }

            let entry = "\"\(clipped)\"@(\(o.x),\(o.y))"
            if seenEntries.contains(entry) { continue }
            seenEntries.insert(entry)

            var score = 2
            for term in taskTerms {
                if low == term { score += 14 }
                else if term.count >= 2 && low.contains(term) { score += 7 }
            }
            // Boost compact button-like labels (1..3 words, <=22 chars) over long prose lines
            if clipped.count <= 22 && clipped.split(separator: " ").count <= 3 {
                score += 2
            }
            let tgt = LiveAXGrounder.LabelTarget(x: o.x, y: o.y, rect: o.rect, label: clipped)
            cands.append(Cand(isAx: false, score: score, order: ax.coordsToLabel.count + idx, entry: entry, target: tgt))
            added += 1
        }

        if added == 0 && !ax.stateLine.isEmpty {
            return (ax, 0)
        }

        cands.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            if $0.isAx != $1.isAx { return $0.isAx }
            return $0.order < $1.order
        }
        let topCands = Array(cands.prefix(maxItems))

        var uiEntries: [String] = []
        var uiLen = 0
        for c in topCands {
            let addLen = (uiEntries.isEmpty ? 0 : 1) + c.entry.count
            if uiLen + addLen > 320 { break }
            uiEntries.append(c.entry)
            uiLen += addLen
        }
        let uiLine = uiEntries.isEmpty ? "" : "UI[\(uiEntries.joined(separator: " "))]"

        // If AX had no live text readouts (e.g. canvas / Electron / --display), enrich State & shortState with top OCR text!
        // Skip tiny window-titlebar chrome (y < 60) when AX already supplied Win:"..." so body content isn't crowded out.
        var stateLine = ax.stateLine
        var shortState = ax.shortState
        let axHasReadout = stateLine.contains("=\"")
        let axHasWinTitle = stateLine.contains("Win:\"")
        if !axHasReadout && !ocr.items.isEmpty {
            let bodyTexts = ocr.items
                .filter { !axHasWinTitle || $0.y >= 60 }
                .map { $0.text.replacingOccurrences(of: "\"", with: "'") }
            let chosen = bodyTexts.isEmpty ? ocr.lines.map { $0.replacingOccurrences(of: "\"", with: "'") } : bodyTexts
            if !chosen.isEmpty {
                let summary = chosen.prefix(2).joined(separator: " | ")
                let clippedSum = summary.count > 72 ? String(summary.prefix(72)) : summary
                if stateLine.isEmpty {
                    stateLine = "State: ocr=\"\(clippedSum)\""
                } else {
                    stateLine += " ocr=\"\(clippedSum)\""
                }
                shortState = String(clippedSum.prefix(28))
            }
        }

        let hasMatch = ax.hasTaskMatch || topCands.contains(where: { !$0.isAx && $0.score >= 8 })
        let merged = LiveAXGrounder.SnapshotResult(
            stateLine: stateLine,
            shortState: shortState,
            uiLine: uiLine,
            liveFrame: ax.liveFrame,
            coordsToLabel: topCands.map { $0.target },
            hasTaskMatch: hasMatch
        )
        return (merged, added)
    }
}
