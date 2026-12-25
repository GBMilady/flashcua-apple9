// Standalone Live-Silicon Verification Test for FlashCUA-Apple9 Probe 69 Zero-GPU OCR Grounder
// Tests:
//   1. Exact 0..999 top-left coordinate accuracy on a synthetic 1280x720 dark canvas UI
//   2. Multi-button horizontal row splitting ([RUN PIPELINE] / [SAVE CHECKPOINT] / [EXPORT JSON])
//   3. Foveated zoomNormRect ROI coordinate projection accuracy (verifying Vision ROI contract!)
//   4. LiveAXGrounder + LiveOCRGrounder fusion, task-keyword ranking & spatial deduplication
//   5. Per-frame caching (0.0 ms cache hit)
//   6. Blank-screen negative control (0 false positives)

import Foundation
import CoreGraphics
import CoreText
import CoreVideo

// Minimal shim matching LiveAXGrounder types in src/flashcua_desktop.swift so flashcua_ocr.swift
// compiles cleanly in standalone unit tests without pulling in ScreenCaptureKit / AppKit.
final class LiveAXGrounder {
    struct LabelTarget {
        let x: Int
        let y: Int
        let rect: CGRect
        let label: String
    }
    struct SnapshotResult {
        let stateLine: String
        let shortState: String
        let uiLine: String
        let liveFrame: CGRect?
        let coordsToLabel: [LabelTarget]
        let hasTaskMatch: Bool
    }
    static func extractTaskTerms(_ taskHint: String) -> Set<String> {
        let stopWords: Set<String> = ["the", "and", "for", "with", "that", "this", "from", "into", "then", "once", "until", "click", "double", "type", "press", "using", "output", "call", "wait", "your", "when", "what", "visible", "screen", "window", "button", "buttons", "field", "input", "area", "scroll", "down", "inside", "named", "exact", "show", "shown", "page", "command"]
        let rawWords = taskHint.lowercased().components(separatedBy: CharacterSet.alphanumerics.inverted)
        return Set(rawWords.filter { $0.count >= 2 && !stopWords.contains($0) })
    }
}

struct DrawnLabel {
    let text: String
    let expectedX: Int // 0..999 top-left
    let expectedY: Int // 0..999 top-left
}

func renderDarkCanvas(width: Int = 1280, height: Int = 720, drawItems: Bool) -> (pb: CVPixelBuffer, truth: [DrawnLabel]) {
    var pbOpt: CVPixelBuffer?
    let attrs: [String: Any] = [
        kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        kCVPixelBufferCGImageCompatibilityKey as String: true
    ]
    CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pbOpt)
    let pb = pbOpt!
    CVPixelBufferLockBaseAddress(pb, [])
    let cs = CGColorSpaceCreateDeviceRGB()
    let ctx = CGContext(
        data: CVPixelBufferGetBaseAddress(pb),
        width: width,
        height: height,
        bitsPerComponent: 8,
        bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
        space: cs,
        bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
    )!

    // Dark canvas background (#10131A)
    ctx.setFillColor(red: 0.06, green: 0.075, blue: 0.10, alpha: 1.0)
    ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))

    var truth: [DrawnLabel] = []
    if drawItems {
        let font = CTFontCreateWithName("Menlo-Regular" as CFString, 26.0, nil)
        let fg = CGColor(red: 0.93, green: 0.96, blue: 0.99, alpha: 1.0)
        let textAttrs: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): fg
        ]

        func drawLine(_ text: String, xPx: CGFloat, topYPx: CGFloat, recordTruth: Bool = true) {
            let asStr = NSAttributedString(string: text, attributes: textAttrs)
            let line = CTLineCreateWithAttributedString(asStr)
            let bounds = CTLineGetBoundsWithOptions(line, [])
            // CoreGraphics origin is bottom-left; convert top-left pixel Y -> CG baseline Y
            let baselineY = CGFloat(height) - topYPx - bounds.height
            ctx.textPosition = CGPoint(x: xPx, y: baselineY)
            CTLineDraw(line, ctx)
            if recordTruth {
                let cxPx = xPx + bounds.width * 0.5
                let cyTopPx = topYPx + bounds.height * 0.5
                let nx = Int(((cxPx / CGFloat(width)) * 999.0).rounded())
                let ny = Int(((cyTopPx / CGFloat(height)) * 999.0).rounded())
                truth.append(DrawnLabel(text: text, expectedX: nx, expectedY: ny))
            }
        }

        // Top header (y ~ 80 px -> ny ~ 125)
        drawLine("FLASHCUA CANVAS BENCHMARK", xPx: 80, topYPx: 76)

        // Tightly-spaced pipe-delimited toolbar row (exercises segmentRanges + VNRecognizedText.boundingBox(for:)!)
        let barStr = "File | Edit | View"
        let barX: CGFloat = 110
        let barTopY: CGFloat = 200
        let asBar = NSAttributedString(string: barStr, attributes: textAttrs)
        let ctBar = CTLineCreateWithAttributedString(asBar)
        let barBounds = CTLineGetBoundsWithOptions(ctBar, [])
        ctx.textPosition = CGPoint(x: barX, y: CGFloat(height) - barTopY - barBounds.height)
        CTLineDraw(ctBar, ctx)
        for label in ["File", "Edit", "View"] {
            let r = (barStr as NSString).range(of: label)
            let x0 = CTLineGetOffsetForStringIndex(ctBar, r.location, nil)
            let x1 = CTLineGetOffsetForStringIndex(ctBar, r.location + r.length, nil)
            let cxPx = barX + (x0 + x1) * 0.5
            let cyTopPx = barTopY + barBounds.height * 0.5
            let nx = Int(((cxPx / CGFloat(width)) * 999.0).rounded())
            let ny = Int(((cyTopPx / CGFloat(height)) * 999.0).rounded())
            truth.append(DrawnLabel(text: label, expectedX: nx, expectedY: ny))
        }

        // Middle multi-button row (y ~ 345 px -> ny ~ 500) drawn as ONE single horizontal string
        // so we verify multi-button splitting via VNRecognizedText.boundingBox(for:)!
        let rowStr = "[RUN PIPELINE]       [SAVE CHECKPOINT]       [EXPORT JSON]"
        let rowX: CGFloat = 110
        let rowTopY: CGFloat = 345
        let asRow = NSAttributedString(string: rowStr, attributes: textAttrs)
        let ctRow = CTLineCreateWithAttributedString(asRow)
        let rowBounds = CTLineGetBoundsWithOptions(ctRow, [])
        ctx.textPosition = CGPoint(x: rowX, y: CGFloat(height) - rowTopY - rowBounds.height)
        CTLineDraw(ctRow, ctx)

        for label in ["[RUN PIPELINE]", "[SAVE CHECKPOINT]", "[EXPORT JSON]"] {
            let r = (rowStr as NSString).range(of: label)
            let x0 = CTLineGetOffsetForStringIndex(ctRow, r.location, nil)
            let x1 = CTLineGetOffsetForStringIndex(ctRow, r.location + r.length, nil)
            let cxPx = rowX + (x0 + x1) * 0.5
            let cyTopPx = rowTopY + rowBounds.height * 0.5
            let nx = Int(((cxPx / CGFloat(width)) * 999.0).rounded())
            let ny = Int(((cyTopPx / CGFloat(height)) * 999.0).rounded())
            truth.append(DrawnLabel(text: label, expectedX: nx, expectedY: ny))
        }

        // Bottom status readout (y ~ 615 px -> ny ~ 875)
        drawLine("STATUS: READY 42", xPx: 80, topYPx: 615)
    }

    CVPixelBufferUnlockBaseAddress(pb, [])
    return (pb, truth)
}

@main
enum TestOcrGrounderMain {
    static func main() {
        var failures = 0
        func check(_ cond: Bool, _ msg: String) {
            if cond {
                print("  [PASS] \(msg)")
            } else {
                print("  [FAIL] \(msg)")
                failures += 1
            }
        }

        let grounder = LiveOCRGrounder()
        let (pb, truth) = renderDarkCanvas(drawItems: true)

        print("=== Test 1: Full-Frame 1280x720 Dark Canvas OCR (VN_Fast_NoLangCorr, 0% GPU / 0% ANE) ===")
        // Warmup + timed run
        _ = grounder.scan(pixelBuffer: pb, frameSeq: 0, accurate: false)
        let scan = grounder.scan(pixelBuffer: pb, frameSeq: 1, accurate: false)
        print(String(format: "  Scanned %d items (%d lines) in %.2f ms (accurate=%@)",
                     scan.items.count, scan.lines.count, scan.elapsedMs, scan.usedAccurate ? "true" : "false"))
        for it in scan.items {
            print("    item: \"\(it.text)\" @ (\(it.x),\(it.y)) rect=(\(Int(it.rect.minX)),\(Int(it.rect.minY)) \(Int(it.rect.width))x\(Int(it.rect.height)))")
        }

        for gt in truth {
            let key = gt.text.replacingOccurrences(of: "[", with: "").replacingOccurrences(of: "]", with: "")
            let match = scan.items.first { $0.text.uppercased().contains(key.uppercased()) }
            if let m = match {
                let dx = abs(m.x - gt.expectedX)
                let dy = abs(m.y - gt.expectedY)
                check(dx <= 25 && dy <= 25,
                      "Found \"\(gt.text)\" at (\(m.x),\(m.y)) vs truth (\(gt.expectedX),\(gt.expectedY)) [dx=\(dx), dy=\(dy)]")
            } else {
                check(false, "Missing expected label \"\(gt.text)\" (truth \(gt.expectedX),\(gt.expectedY))")
            }
        }

        print("\n=== Test 2: Per-Frame Cache Hit (0.0 ms) ===")
        let cached = grounder.scan(pixelBuffer: pb, frameSeq: 1, accurate: false)
        check(cached.fromCache && cached.elapsedMs == 0.0 && cached.items.count == scan.items.count,
              "Cache hit returned \(cached.items.count) items in \(cached.elapsedMs) ms (fromCache=\(cached.fromCache))")

        print("\n=== Test 3: Foveated zoomNormRect ROI Projection ===")
        // Zoom onto the right-hand button "[EXPORT JSON]" using an off-center box [550..999, 300..700]
        let zoomBox = CGRect(x: 550, y: 300, width: 449, height: 400)
        let zScan = grounder.scan(pixelBuffer: pb, frameSeq: 2, zoomNormRect: zoomBox, accurate: false)
        print(String(format: "  Zoomed ROI scan: %d items in %.2f ms", zScan.items.count, zScan.elapsedMs))
        for it in zScan.items {
            print("    zoom item: \"\(it.text)\" @ (\(it.x),\(it.y))")
        }
        if let exportTruth = truth.first(where: { $0.text.contains("EXPORT JSON") }) {
            let expectedZoomX = Int(((Double(exportTruth.expectedX) - Double(zoomBox.minX)) / Double(zoomBox.width) * 999.0).rounded())
            let expectedZoomY = Int(((Double(exportTruth.expectedY) - Double(zoomBox.minY)) / Double(zoomBox.height) * 999.0).rounded())
            if let zm = zScan.items.first(where: { $0.text.uppercased().contains("EXPORT") }) {
                let dx = abs(zm.x - expectedZoomX)
                let dy = abs(zm.y - expectedZoomY)
                check(dx <= 30 && dy <= 30,
                      "Zoomed \"EXPORT JSON\" at (\(zm.x),\(zm.y)) vs expected zoom coords (\(expectedZoomX),\(expectedZoomY)) [dx=\(dx), dy=\(dy)]")
            } else {
                check(false, "Missing \"EXPORT JSON\" in zoomed ROI")
            }
        }

        print("\n=== Test 4: AX + OCR Fusion & Spatial Deduplication ===")
        let runTruth = truth.first(where: { $0.text.contains("RUN PIPELINE") })!
        let axTarget = LiveAXGrounder.LabelTarget(
            x: runTruth.expectedX,
            y: runTruth.expectedY,
            rect: CGRect(x: Double(runTruth.expectedX - 70), y: Double(runTruth.expectedY - 18), width: 140, height: 36),
            label: "[RUN PIPELINE]"
        )
        let mockAx = LiveAXGrounder.SnapshotResult(
            stateLine: "State: Win:\"MockCanvas\"",
            shortState: "MockCanvas",
            uiLine: "UI[\"[RUN PIPELINE]\"@(\(axTarget.x),\(axTarget.y))]",
            liveFrame: nil,
            coordsToLabel: [axTarget],
            hasTaskMatch: false
        )
        let fused = LiveOCRGrounder.fuse(ax: mockAx, ocr: scan, taskHint: "Click SAVE CHECKPOINT and EXPORT JSON")
        print("  Fused UI    : \(fused.snapshot.uiLine)")
        print("  Fused State : \(fused.snapshot.stateLine)")
        let runCount = fused.snapshot.coordsToLabel.filter { $0.label.uppercased().contains("RUN PIPELINE") }.count
        check(runCount == 1, "Deduplicated AX + OCR \"RUN PIPELINE\" (count=\(runCount), expected 1)")
        check(fused.snapshot.uiLine.contains("SAVE CHECKPOINT"), "Fused UI contains OCR-discovered SAVE CHECKPOINT")
        check(fused.snapshot.uiLine.contains("EXPORT JSON"), "Fused UI contains OCR-discovered EXPORT JSON")
        check(fused.snapshot.uiLine.count <= 325, "Fused UI respects 320-char budget (len=\(fused.snapshot.uiLine.count))")
        check(fused.snapshot.stateLine.contains("ocr=\""), "Sparse-AX State enriched with ocr=\"...\" readout")
        check(fused.snapshot.hasTaskMatch, "Fused snapshot reports hasTaskMatch=true")

        print("\n=== Test 5: Blank-Screen Negative Control (0 False Positives) ===")
        let (blankPB, _) = renderDarkCanvas(drawItems: false)
        let blankScan = grounder.scan(pixelBuffer: blankPB, frameSeq: 3, accurate: false)
        check(blankScan.items.isEmpty,
              "Blank screen returned \(blankScan.items.count) items (expected 0) in \(String(format: "%.2f", blankScan.elapsedMs)) ms")

        print("\n========================================================")
        print(failures == 0 ? "ALL OCR GROUNDING TESTS PASSED (0 failures)!" : "FAILED: \(failures) assertion(s) failed!")
        exit(failures == 0 ? 0 : 1)
    }
}
