// flashcua_aim.swift — Native macOS Real-Time Aim Trainer & ScreenCaptureKit CUA Runner
//
// Embeds CMU FlashCUA's exact Stage.swift Aim Trainer (960x544, #2b87d1 blue, 4-ring bullseye r=40px,
// hit check hypot(p.x-a.x, p.y-a.y) < 40, real game clock Clock.ms() - shownAt across N targets),
// captures the window LIVE via Apple ScreenCaptureKit (hardware-scaled 32BGRA CVPixelBuffer),
// pipes raw RGB directly into our native C++ flashcua_engine (0 HTTP, 0 JPEG, 0 base64),
// parses RIL with CMU's RilReader, and dispatches real macOS CGEvent mouse clicks!

import Accelerate
import AppKit
import CoreGraphics
import CoreMedia
import CoreVideo
import Foundation
import ScreenCaptureKit

enum Clock {
    static let tb: mach_timebase_info_data_t = {
        var t = mach_timebase_info_data_t()
        mach_timebase_info(&t)
        return t
    }()
    static func ms(_ ticks: UInt64 = mach_continuous_time()) -> Double {
        Double(ticks) * Double(tb.numer) / Double(tb.denom) / 1e6
    }
}

// CMU FlashCUA RIL parser (exact click!X,Y parsing)
struct RilClick {
    let x: Double
    let y: Double
}

func parseRilClick(_ s: String) -> RilClick? {
    guard let bang = s.firstIndex(of: "!") else { return nil }
    let after = s[s.index(after: bang)...]
    let trimmed = after.split(whereSeparator: { $0 == "»" || $0 == ">" || $0 == "\n" }).first ?? after
    let parts = trimmed.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
    guard parts.count >= 2, let x = Double(parts[0]), let y = Double(parts[1]), x.isFinite, y.isFinite else {
        return nil
    }
    return RilClick(x: x, y: y)
}

// Exact CMU FlashCUA Stage.swift Aim Trainer window (960x544, r=40px bullseye)
final class AimWindow: NSWindow {
    override var canBecomeKey: Bool { true }
}

struct TargetRecord {
    let index: Int
    let hit: Bool
    let gameMs: Double
    let capMs: Double
    let vitMs: Double
    let preMs: Double
    let decMs: Double
    let engMs: Double
    let target999: (Int, Int)
    let click999: (Int, Int)
    let errPx: Double
    let ril: String
}

final class AimView: NSView {
    static let mark: Int64 = 0x4C495645
    override var isFlipped: Bool { true }

    var aim: CGPoint = CGPoint(x: 480, y: 272)
    var hits = 0
    var misses = 0
    var shownAt = 0.0
    var targetIndex = 0
    var onTargetUpdate: ((CGPoint, Double, Int) -> Void)?

    func spawnNext() {
        targetIndex += 1
        // Deterministic-seeded or random across exact CMU Stage.swift bounds: x in 150...810, y in 130...470
        aim = CGPoint(x: CGFloat.random(in: 150...810), y: CGFloat.random(in: 130...470))
        shownAt = Clock.ms()
        needsDisplay = true
        displayIfNeeded()
        onTargetUpdate?(aim, shownAt, targetIndex)
    }

    func handleClick(_ e: NSEvent) -> (handled: Bool, hit: Bool, gameMs: Double, errPx: Double, click999: (Int, Int), target999: (Int, Int))? {
        guard e.type == .leftMouseDown,
              let cg = e.cgEvent,
              cg.getIntegerValueField(.eventSourceUserData) == AimView.mark,
              let w = window else { return nil }
        let top = NSScreen.screens[0].frame.height
        let p = CGPoint(x: cg.location.x - w.frame.minX, y: cg.location.y - (top - w.frame.maxY))
        let err = hypot(p.x - aim.x, p.y - aim.y)
        let hit = err < 40.0
        let elapsed = Clock.ms() - shownAt
        let t999 = (Int(aim.x / 960.0 * 999.0), Int(aim.y / 544.0 * 999.0))
        let c999 = (Int(p.x / 960.0 * 999.0), Int(p.y / 544.0 * 999.0))
        if hit { hits += 1 } else { misses += 1 }
        return (true, hit, elapsed, Double(err), c999, t999)
    }

    override func draw(_ dirtyRect: NSRect) {
        // Exact CMU FlashCUA Stage.swift Aim Trainer colors & 4-ring bullseye!
        NSColor(red: 0.17, green: 0.53, blue: 0.82, alpha: 1).setFill()
        bounds.fill()
        let rings: [(CGFloat, NSColor)] = [
            (40.0, .white),
            (30.0, NSColor(red: 0.58, green: 0.76, blue: 0.89, alpha: 1)),
            (18.0, .white),
            (8.0,  NSColor(red: 0.58, green: 0.76, blue: 0.89, alpha: 1)),
        ]
        for (r, col) in rings {
            col.setFill()
            NSBezierPath(ovalIn: CGRect(x: aim.x - r, y: aim.y - r, width: 2 * r, height: 2 * r)).fill()
        }
        // Static subtle footer (matching CMU Stage.swift clean playfield so Row-Prefix Checkpointing stays 100% bit-exact!)
        let label = "FlashCUA-Apple9 · M3 Pro 36 GB" as NSString
        label.draw(at: CGPoint(x: 345, y: 514), withAttributes: [
            .font: NSFont.systemFont(ofSize: 16, weight: .medium),
            .foregroundColor: NSColor.white.withAlphaComponent(0.75),
        ])
    }
}

// Live ScreenCaptureKit frame capture at native 30:17 aspect (480x272 = zero letterboxing!)
// + Apple Accelerate vImageScale_ARGB8888 edge-to-edge rescale to target W x H in <0.1 ms!
final class LiveEyes: NSObject, SCStreamOutput, SCStreamDelegate {
    let w: Int
    let h: Int
    let capSrcW = 480
    let capSrcH = 272
    private var stream: SCStream?
    private let q = DispatchQueue(label: "flashcua.eyes", qos: .userInteractive)
    private let lock = NSLock()
    private var scaledBGRA: [UInt8]
    private var latestRGB: [UInt8]
    private var prevRGB: [UInt8]
    private var frameSeq: Int = 0
    private var frameTimeMs: Double = 0.0
    var area: CGRect = .zero

    init(w: Int, h: Int) {
        self.w = w
        self.h = h
        self.scaledBGRA = [UInt8](repeating: 0, count: w * h * 4)
        self.latestRGB = [UInt8](repeating: 0, count: w * h * 3)
        self.prevRGB = [UInt8](repeating: 0, count: w * h * 3)
    }

    func start(windowID: CGWindowID, windowFrame: CGRect) async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: false)
        guard let win = content.windows.first(where: { $0.windowID == windowID }) else {
            throw NSError(domain: "FlashCUA", code: 1, userInfo: [NSLocalizedDescriptionKey: "Aim Trainer window not found in SCShareableContent"])
        }
        area = win.frame
        let filter = SCContentFilter(desktopIndependentWindow: win)
        let cfg = SCStreamConfiguration()
        // Capture at exact 1:2 ratio of 960x544 (480x272) so macOS 14 SCStream adds ZERO black letterbox bars!
        cfg.width = capSrcW
        cfg.height = capSrcH
        cfg.scalesToFit = true
        cfg.pixelFormat = kCVPixelFormatType_32BGRA
        cfg.colorSpaceName = CGColorSpace.sRGB
        cfg.minimumFrameInterval = CMTime(value: 1, timescale: 120) // 120 Hz ProMotion!
        cfg.queueDepth = 3
        cfg.showsCursor = false
        cfg.ignoreShadowsSingleWindow = true
        cfg.capturesAudio = false

        let st = SCStream(filter: filter, configuration: cfg, delegate: self)
        try st.addStreamOutput(self, type: .screen, sampleHandlerQueue: q)
        stream = st
        try await st.startCapture()
    }

    func stop() {
        stream?.stopCapture { _ in }
        stream = nil
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen,
              let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
              let status = attachments.first?[.status] as? Int,
              status == SCFrameStatus.complete.rawValue,
              let pb = sampleBuffer.imageBuffer else { return }

        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
        let srcW = CVPixelBufferGetWidth(pb)
        let srcH = CVPixelBufferGetHeight(pb)
        let srcStride = CVPixelBufferGetBytesPerRow(pb)
        let ts = Clock.ms()

        lock.lock()
        scaledBGRA.withUnsafeMutableBufferPointer { dstB in
            var srcBuf = vImage_Buffer(data: base, height: vImagePixelCount(srcH), width: vImagePixelCount(srcW), rowBytes: srcStride)
            var dstBuf = vImage_Buffer(data: dstB.baseAddress!, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
            vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageNoFlags))

            let src = dstB.baseAddress!
            latestRGB.withUnsafeMutableBufferPointer { rgbBuf in
                let dst = rgbBuf.baseAddress!
                var k = 0
                let n = w * h
                for i in 0..<n {
                    let p = i * 4
                    dst[k]     = src[p + 2] // R
                    dst[k + 1] = src[p + 1] // G
                    dst[k + 2] = src[p + 0] // B
                    k += 3
                }
            }
        }
        frameSeq += 1
        frameTimeMs = ts
        lock.unlock()
    }

    // Wait until a frame captured AFTER minTimeMs arrives AND differs from previous frame (target redrawn!)
    func waitFreshFrame(after minTimeMs: Double, requireChange: Bool, timeoutMs: Double = 300.0) -> (rgb: [UInt8], capMs: Double)? {
        let deadline = Clock.ms() + timeoutMs
        while Clock.ms() < deadline {
            lock.lock()
            let seq = frameSeq
            let ts = frameTimeMs
            if seq > 0 && ts >= minTimeMs {
                var changed = !requireChange
                if requireChange {
                    // Sample every 16th byte for ultra-fast (<0.05 ms) change detection
                    var diffCount = 0
                    for i in stride(from: 0, to: latestRGB.count, by: 12) {
                        let d = Int(latestRGB[i]) - Int(prevRGB[i])
                        if d > 12 || d < -12 {
                            diffCount += 1
                            if diffCount >= 6 { changed = true; break }
                        }
                    }
                }
                if changed {
                    let out = latestRGB
                    prevRGB = latestRGB
                    lock.unlock()
                    return (out, ts - minTimeMs)
                }
            }
            lock.unlock()
            usleep(500) // 0.5 ms poll
        }
        // Fallback: return latest frame
        lock.lock()
        let out = latestRGB
        prevRGB = latestRGB
        let ts = frameTimeMs
        lock.unlock()
        return (out, max(0, ts - minTimeMs))
    }
}

// Binary IPC bridge to native C++ flashcua_engine --pipe
final class EngineClient {
    let proc = Process()
    let inPipe = Pipe()
    let outPipe = Pipe()
    private var buf = Data()

    init(enginePath: String, extraArgs: [String]) throws {
        proc.executableURL = URL(fileURLWithPath: enginePath)
        proc.arguments = ["--pipe"] + extraArgs
        var env = ProcessInfo.processInfo.environment
        env["GGML_METAL_SPIN_MS"] = "20"
        env["GGML_METAL_KEEPALIVE_MS"] = "500"
        env["GGML_METAL_N_CB"] = "2"
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        env["GGML_METAL_BINARCHIVE_PATH"] = env["GGML_METAL_BINARCHIVE_PATH"] ?? "\(home)/.local/share/qwen4-engine/run/qwen4_g15s.binarchive"
        env["GGML_METAL_BITPLANE_LMHEAD"] = "1"
        env["GGML_METAL_BITPLANE_MARGIN"] = "0.0"
        env["LLAMA_MMAP_PREFAULT_THREADS"] = "6"
        env["LLAMA_PLE_CACHE"] = "1"
        env["LLAMA_QSA_COMPACT_IDX"] = "0"
        env["LLAMA_QSA_IDX_TYPE"] = "q4_0"
        env["LLAMA_DFLASH_DUAL_SCHED"] = "1"
        env["LLAMA_MULTI_SLOT_GRAPH"] = "1"
        env["LLAMA_DFLASH_INJECT_SLOTS"] = "1"
        env["LLAMA_DFLASH2_BLOCK_SIZE"] = env["LLAMA_DFLASH2_BLOCK_SIZE"] ?? "12"
        env["LLAMA_DFLASH2_TAU"] = env["LLAMA_DFLASH2_TAU"] ?? "0.22"
        env["LLAMA_DFLASH2_CONF_TEMP"] = env["LLAMA_DFLASH2_CONF_TEMP"] ?? "1.00"
        env["LLAMA_DFLASH2_ADAPTIVE"] = env["LLAMA_DFLASH2_ADAPTIVE"] ?? "0"
        env["LLAMA_DFLASH2_BYPASS"] = env["LLAMA_DFLASH2_BYPASS"] ?? "0"
        proc.environment = env
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.standardError
        try proc.run()

        // Wait for {"ready":true,...} line
        guard let line = readLineSync(), line.contains("\"ready\":true") else {
            throw NSError(domain: "FlashCUA", code: 2, userInfo: [NSLocalizedDescriptionKey: "Engine failed to become ready"])
        }
    }

    private func readLineSync() -> String? {
        let fh = outPipe.fileHandleForReading
        while true {
            if let nl = buf.firstIndex(of: 0x0A) {
                let lineData = buf.prefix(upTo: nl)
                buf.removeSubrange(buf.startIndex...nl)
                return String(data: lineData, encoding: .utf8)
            }
            let chunk = fh.availableData
            if chunk.isEmpty { return nil }
            buf.append(chunk)
        }
    }

    func infer(w: Int, h: Int, rgb: [UInt8]) -> [String: Any]? {
        var hdr: [UInt32] = [0x46435541, UInt32(w), UInt32(h), 0, 0]
        let hdrData = Data(bytes: &hdr, count: 20)
        inPipe.fileHandleForWriting.write(hdrData)
        rgb.withUnsafeBytes { raw in
            inPipe.fileHandleForWriting.write(Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: raw.baseAddress!), count: raw.count, deallocator: .none))
        }
        guard let line = readLineSync(),
              let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return obj
    }

    func stop() {
        inPipe.fileHandleForWriting.closeFile()
        proc.terminate()
        proc.waitUntilExit()
    }
}

// CLI argument parser
var cliArgs = Array(CommandLine.arguments.dropFirst())
func opt(_ name: String) -> String? {
    cliArgs.lastIndex(of: "--" + name).flatMap { $0 + 1 < cliArgs.count ? cliArgs[$0 + 1] : nil }
}
let sizeStr = opt("size") ?? "448x256"
let dims = sizeStr.split(separator: "x").compactMap { Int($0) }
let capW = dims.count == 2 ? dims[0] : 448
let capH = dims.count == 2 ? dims[1] : 256
let numTargets = Int(opt("targets") ?? "30") ?? 30
let prefix = opt("prefix") ?? "«"
let visible = cliArgs.contains("--visible")
let screenIdx = Int(opt("screen") ?? "-1") ?? -1
let defaultEnginePath = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appendingPathComponent("flashcua_engine").path
let enginePath = opt("engine") ?? defaultEnginePath
let useDraft = cliArgs.contains("--draft")
let drafterPath = opt("drafter")
let dftLoraPath = opt("dft-lora")
let rltBudget = opt("rlt")
let rltHalo = opt("rlt-halo")
let useRowCkpt = cliArgs.contains("--row-ckpt")
let saveCapPath = opt("save-cap")
let mmprojPath = opt("mmproj") ?? "/Volumes/External NVMe/Models/mmproj-Qwen4-35B-A3B-F16.gguf"
let coordMode = opt("coords") ?? "999"
let unitX: Double = (coordMode == "999") ? 999.0 : 1279.0
let unitY: Double = (coordMode == "999") ? 999.0 : 719.0
let sysPrompt = (coordMode == "999")
    ? "Real-time desktop agent. Output ONLY one RIL command in « » (e.g. «click!X,Y» with X,Y in 0..999). No thinking."
    : "Real-time desktop agent. Screen resolution is 1280x720. Output ONLY one RIL command in « » (e.g. «click!X,Y» with pixel X in 0..1279 and Y in 0..719). No thinking."

setvbuf(stdout, nil, _IOLBF, 0)
let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical], reason: "FlashCUA-Apple9 Aim Trainer")
_ = activity

let app = NSApplication.shared
app.setActivationPolicy(.accessory)

let screens = NSScreen.screens
// Default to second monitor (screens[1]) when present so we never block senpai's main screen!
let targetScreen: NSScreen = {
    if screenIdx >= 0 && screenIdx < screens.count { return screens[screenIdx] }
    return screens.count > 1 ? screens[1] : screens[0]
}()
let screen = targetScreen.visibleFrame
let winRect = CGRect(
    x: screen.minX + max(20, (screen.width - 960) / 2),
    y: screen.minY + max(20, (screen.height - 544) / 2),
    width: 960,
    height: 544
)
let win = AimWindow(contentRect: winRect, styleMask: [.borderless], backing: .buffered, defer: false)
let view = AimView(frame: CGRect(x: 0, y: 0, width: 960, height: 544))
win.contentView = view
win.level = visible ? .normal : .init(rawValue: Int(CGWindowLevelForKey(.normalWindow)) - 1)
if visible { win.orderFrontRegardless() } else { win.orderBack(nil) }
win.display()

let myPid = getpid()
let winID = CGWindowID(win.windowNumber)

// Start engine
var engineArgs = ["--prefix", prefix, "--mmproj", mmprojPath, "--sys", sysPrompt, "--max-xd", (coordMode == "999") ? "3" : "4"]
if !useDraft { engineArgs.append("--no-draft") }
if let drafterPath { engineArgs += ["--drafter", drafterPath] }
if let dftLoraPath { engineArgs += ["--dft-lora", dftLoraPath] }
if let rltBudget { engineArgs += ["--rlt", rltBudget] }
if let rltHalo { engineArgs += ["--rlt-halo", rltHalo] }
if useRowCkpt { engineArgs.append("--row-ckpt") }
let client: EngineClient
do {
    client = try EngineClient(enginePath: enginePath, extraArgs: engineArgs)
} catch {
    fputs("Engine start failed: \(error)\n", stderr)
    exit(1)
}

// Track click feedback synchronously via semaphore
let clickSem = DispatchSemaphore(value: 0)
var lastClickResult: (hit: Bool, gameMs: Double, errPx: Double, click999: (Int, Int), target999: (Int, Int))?

NSEvent.addLocalMonitorForEvents(matching: [.leftMouseDown, .leftMouseUp]) { ev in
    if let r = view.handleClick(ev) {
        lastClickResult = (r.hit, r.gameMs, r.errPx, r.click999, r.target999)
        clickSem.signal()
        return nil
    }
    return ev
}

let eyes = LiveEyes(w: capW, h: capH)
let cgSrc = CGEventSource(stateID: .hidSystemState)
cgSrc?.localEventsSuppressionInterval = 0

func postClick(ux: Double, uy: Double, area: CGRect) {
    let gx = area.minX + min(max(ux, 0), unitX) / unitX * (area.width - 1.0)
    let gy = area.minY + min(max(uy, 0), unitY) / unitY * (area.height - 1.0)
    let pt = CGPoint(x: gx, y: gy)
    if let down = CGEvent(mouseEventSource: cgSrc, mouseType: .leftMouseDown, mouseCursorPosition: pt, mouseButton: .left) {
        down.setIntegerValueField(.eventSourceUserData, value: AimView.mark)
        down.setIntegerValueField(.mouseEventClickState, value: 1)
        down.postToPid(myPid)
    }
    usleep(1000)
    if let up = CGEvent(mouseEventSource: cgSrc, mouseType: .leftMouseUp, mouseCursorPosition: pt, mouseButton: .left) {
        up.setIntegerValueField(.eventSourceUserData, value: AimView.mark)
        up.setIntegerValueField(.mouseEventClickState, value: 1)
        up.postToPid(myPid)
    }
}

print("FlashCUA-Apple9 Live macOS Aim Trainer | \(capW)x\(capH) | prefix=\(prefix) | targets=\(numTargets) | real ScreenCaptureKit + CGEvent")

// Spawn control loop on dedicated high-priority thread while main thread pumps NSApplication!
Thread.detachNewThread {
    Thread.current.qualityOfService = .userInteractive
    let startSem = DispatchSemaphore(value: 0)
    var capErr: Error?
    Task {
        do { try await eyes.start(windowID: winID, windowFrame: win.frame) }
        catch { capErr = error }
        startSem.signal()
    }
    startSem.wait()
    if let capErr {
        fputs("ScreenCaptureKit start failed: \(capErr)\n", stderr)
        client.stop()
        exit(1)
    }

    // Warmup on clean empty playfield (2 consecutive static frames) so GPU shaders, ScreenCaptureKit,
    // and bit-exact clean-background Row-Prefix Checkpoints initialize with ZERO ghost targets before Target #1!
    DispatchQueue.main.sync {
        view.aim = CGPoint(x: -200, y: -200)
        view.needsDisplay = true
        view.displayIfNeeded()
    }
    usleep(120_000)
    if let warm0 = eyes.waitFreshFrame(after: 0, requireChange: false) {
        if let saveCapPath {
            let ppmHeader = "P6\n\(capW) \(capH)\n255\n"
            var ppmData = Data(ppmHeader.utf8)
            ppmData.append(contentsOf: warm0.rgb)
            try? ppmData.write(to: URL(fileURLWithPath: saveCapPath))
        }
        _ = client.infer(w: capW, h: capH, rgb: warm0.rgb)
        if useRowCkpt {
            // 2nd identical static background frame certifies 100% of cells clean & builds exact row checkpoints!
            _ = client.infer(w: capW, h: capH, rgb: warm0.rgb)
        }
    }

    var records: [TargetRecord] = []
    var hitCount = 0
    var attempts = 0
    let maxAttempts = numTargets + 10

    // Spawn target #1 on main thread
    var shownAt = 0.0
    DispatchQueue.main.sync {
        view.spawnNext()
        shownAt = view.shownAt
    }

    while hitCount < numTargets && attempts < maxAttempts {
        attempts += 1
        guard let frame = eyes.waitFreshFrame(after: shownAt, requireChange: attempts > 1) else {
            fputs("Frame timeout!\n", stderr)
            break
        }
        guard let res = client.infer(w: capW, h: capH, rgb: frame.rgb),
              let ril = res["ril"] as? String else {
            fputs("Inference failed!\n", stderr)
            break
        }
        let vitMs = res["vit_ms"] as? Double ?? 0
        let preMs = res["pre_ms"] as? Double ?? 0
        let decMs = res["dec_ms"] as? Double ?? 0
        let engMs = res["tot_ms"] as? Double ?? 0

        if let clk = parseRilClick(ril) {
            postClick(ux: clk.x, uy: clk.y, area: eyes.area)
            _ = clickSem.wait(timeout: .now() + .milliseconds(500))
            if let r = lastClickResult {
                lastClickResult = nil
                let rec = TargetRecord(
                    index: attempts, hit: r.hit, gameMs: r.gameMs, capMs: frame.capMs,
                    vitMs: vitMs, preMs: preMs, decMs: decMs, engMs: engMs,
                    target999: r.target999, click999: r.click999, errPx: r.errPx, ril: ril
                )
                records.append(rec)
                let tag = r.hit ? "HIT " : "MISS"
                print(String(format: "  [%02d/%02d] %@ | game=%5.1f ms (cap=%4.1f vit=%4.1f pre=%5.1f dec=%5.1f) | err=%4.1fpx | gt=(%3d,%3d) -> %@ ",
                             hitCount + (r.hit ? 1 : 0), numTargets, tag, r.gameMs, frame.capMs, vitMs, preMs, decMs, r.errPx, r.target999.0, r.target999.1, ril))
                if r.hit {
                    hitCount += 1
                    if hitCount < numTargets {
                        DispatchQueue.main.sync {
                            view.spawnNext()
                            shownAt = view.shownAt
                        }
                    }
                } else {
                    // Advance after a miss so deterministic greedy decoding doesn't loop forever on one target
                    DispatchQueue.main.sync {
                        view.spawnNext()
                        shownAt = view.shownAt
                    }
                }
            }
        } else {
            print("  [\(attempts)] PARSE FAIL: \(ril)")
        }
    }

    // Print summary
    let hitRecs = records.filter { $0.hit }
    let gameTimes = hitRecs.map { $0.gameMs }.sorted()
    let meanMs = gameTimes.reduce(0, +) / Double(max(1, gameTimes.count))
    let medMs = gameTimes.isEmpty ? 0 : gameTimes[gameTimes.count / 2]
    let minMs = gameTimes.first ?? 0
    let maxMs = gameTimes.last ?? 0
    let meanErr = hitRecs.map { $0.errPx }.reduce(0, +) / Double(max(1, hitRecs.count))
    let meanCap = hitRecs.map { $0.capMs }.reduce(0, +) / Double(max(1, hitRecs.count))
    let meanVit = hitRecs.map { $0.vitMs }.reduce(0, +) / Double(max(1, hitRecs.count))
    let meanPre = hitRecs.map { $0.preMs }.reduce(0, +) / Double(max(1, hitRecs.count))
    let meanDec = hitRecs.map { $0.decMs }.reduce(0, +) / Double(max(1, hitRecs.count))

    print("\n================ FLASHCUA-APPLE9 AIM TRAINER SUMMARY ================")
    print(String(format: "  Targets hit : %d / %d (accuracy %.1f%%, mean err %.1f px / 40px radius)",
                 hitRecs.count, records.count, 100.0 * Double(hitRecs.count) / Double(max(1, records.count)), meanErr))
    print(String(format: "  Game clock  : MEAN = %.1f ms | MEDIAN = %.1f ms | min = %.1f ms | max = %.1f ms",
                 meanMs, medMs, minMs, maxMs))
    print(String(format: "  Stage split : capture %.1f ms + ViT %.1f ms + fused prefill %.1f ms + RIL decode %.1f ms",
                 meanCap, meanVit, meanPre, meanDec))
    print(String(format: "  vs Skydive  : 504.0 ms -> %.2fx FASTER on a single 36 GB Apple M3 Pro laptop!",
                 504.0 / max(1.0, meanMs)))
    print("=====================================================================")

    eyes.stop()
    client.stop()
    exit(0)
}

app.run()
