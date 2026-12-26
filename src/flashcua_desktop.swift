// flashcua_desktop.swift — Native macOS Real-Time Desktop CUA Controller for FlashCUA-Apple9
//
// Gives Nei-chan (Qwen4-35B-A3B-Cyber-Q4_K_M) real live macOS desktop perception and control:
//   - Live ScreenCaptureKit capture of any display (--display N, default Monitor #2) or single window (--window "Name")
//   - Zero-letterbox native-aspect capture + Accelerate vImage SIMD RGB24 rescale
//   - Zero-HTTP binary 'FCUA' IPC pipe to native C++ flashcua_engine (Sparse-RLT + DFlash2-RIL v2)
//   - Full CMU RIL grammar parser + macOS CGEvent executor (click/double/triple/right/middle/move/drag/scroll/type/key/modifiers/noop/done/fail)
//   - Built-in safety guardrails: --dry-run, --confirm, --once, --max-steps, strict rect clamping, --keep-pointer, and global ESC kill switch.

import Accelerate
import AppKit
import ApplicationServices
import Carbon.HIToolbox
import CoreGraphics
import CoreMedia
import CoreVideo
import Darwin
import Foundation
import IOSurface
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

// MARK: - Full CMU RIL Parser

enum RilStep: Equatable {
    case event(String, [String], [String]) // name, args, held modifiers
    case text(String)                      // quoted type!"..." payload
    case bad(String)
}

struct RilReader {
    private enum At { case outside, name, args, quoted, typed, after, broken }
    private var at = At.outside
    private var name = ""
    private var args: [String] = []
    private var word = ""
    private var keys: [String] = []
    private var inKeys = false
    private var escape = ""
    private var out: [RilStep] = []
    private var run = ""

    mutating func feed(_ s: Substring) -> [RilStep] {
        out = []
        for c in s { take(c) }
        if !run.isEmpty { out.append(.text(run)); run = "" }
        return out
    }

    private mutating func endWord() {
        let w = word.trimmingCharacters(in: .whitespaces)
        word = ""
        if !w.isEmpty {
            if inKeys { keys.append(w) } else { args.append(w) }
        }
    }

    private mutating func endEvent() {
        endWord()
        let n = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if at != .after && !n.isEmpty {
            out.append(.event(n, args, keys))
        }
        name = ""; args = []; keys = []; inKeys = false
    }

    private mutating func inString(_ c: Character) -> (String?, Bool) {
        if escape.isEmpty {
            if c == "\\" { escape = "\\"; return (nil, false) }
            return c == "\"" ? (nil, true) : (String(c), false)
        }
        if escape == "\\" {
            switch c {
            case "n": escape = ""; return ("\n", false)
            case "t": escape = ""; return ("\t", false)
            case "r": escape = ""; return ("\r", false)
            case "u": escape = "\\u"; return (nil, false)
            default:  escape = ""; return (String(c), false)
            }
        }
        // In \uXXXX escape: only consume ASCII hex digits so Windows paths ("C:\users") or unterminated "\u"" never eat quotes/»!
        let isHex = c.isASCII && (c.isNumber || ("a"..."f").contains(c.lowercased()))
        if !isHex {
            let literal = escape
            escape = ""
            if c == "\"" { return (literal, true) }
            return (literal + String(c), false)
        }
        escape.append(c)
        if escape.count == 6 {
            let v = UInt32(escape.dropFirst(2), radix: 16)
            escape = ""
            return (v.flatMap(Unicode.Scalar.init).map { String(Character($0)) } ?? "", false)
        }
        return (nil, false)
    }

    private mutating func take(_ c: Character) {
        switch at {
        case .outside:
            if c == "«" { at = .name }
        case .name:
            if c == "!" {
                at = .args
                name = name.trimmingCharacters(in: .whitespacesAndNewlines)
            } else if c == "»" {
                let n = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
                if ["noop", "wait", "done", "fail", "clear", "unzoom"].contains(n) {
                    out.append(.event(n, [], []))
                } else if !n.isEmpty {
                    out.append(.bad(n))
                }
                name = ""; at = .outside
            } else if c.isLetter || c == "_" || c.isWhitespace {
                name.append(c)
            } else {
                fail(c)
            }
        case .args:
            if c == "\"" {
                if name.lowercased() == "type" { at = .typed } else { at = .quoted; word = "" }
            } else if c == "," {
                endWord()
            } else if c == "(" {
                endWord(); inKeys = true
            } else if c == ")" {
                endWord(); inKeys = false
            } else if c == ">" {
                endEvent(); at = .name
            } else if c == "»" {
                endEvent(); at = .outside
            } else {
                word.append(c)
            }
        case .quoted:
            if c == "»" && escape.isEmpty {
                // Recover cleanly from unterminated quoted argument so trailing actions aren't swallowed
                if inKeys { keys.append(word) } else { args.append(word) }
                word = ""; endEvent(); at = .outside
            } else {
                let (s, done) = inString(c)
                if let s { word += s }
                if done {
                    if inKeys { keys.append(word) } else { args.append(word) }
                    word = ""; at = .args
                }
            }
        case .typed:
            if c == "»" && escape.isEmpty {
                // Recover cleanly from unterminated type!"...»
                out.append(.text(run)); run = ""
                name = ""; args = []; keys = []; inKeys = false
                at = .outside
            } else {
                let (s, done) = inString(c)
                if let s { run += s }
                if done {
                    out.append(.text(run)); run = ""
                    at = .after
                }
            }
        case .after:
            if c == ">" { endEvent(); at = .name }
            else if c == "»" { endEvent(); at = .outside }
            else if !c.isWhitespace { fail(c) }
        case .broken:
            if c == "»" { at = .outside }
        }
    }

    private mutating func fail(_ c: Character) {
        out.append(.bad("\(name)\(c)"))
        name = ""; args = []; keys = []; word = ""; inKeys = false
        at = (c == "»") ? .outside : .broken
    }
}

// MARK: - Full macOS CGEvent Hands (ported & hardened from CMU FlashCUA Hands.swift)

final class DesktopHands {
    let area: () -> CGRect
    let activeRect: () -> CGRect
    let targetWindowID: () -> CGWindowID?
    var units = (999.0, 999.0)
    let targetPid: pid_t?
    let backgroundMode: Bool
    let dry: Bool
    let keepPointer: Bool
    let showCursor: Bool
    let checkAbort: () -> Bool
    static let mark: Int64 = 0x4C495645

    // Use .privateState so Nei-chan's virtual keyboard/mouse modifier state is 100% isolated
    // from the user's physical Shift/Cmd/Opt/Ctrl keys on Monitor #1!
    private let src = CGEventSource(stateID: .privateState)
    private var at = CGPoint.zero
    private var heldKeys: [(String, CGKeyCode)] = []
    private var heldFlags: CGEventFlags = []
    private var mouseHeld = false
    private var lastHitEl: AXUIElement? = nil
    private(set) var lastActionHitSummary: String = ""
    private(set) var lastActionStatusTag: String = ""
    private(set) var lastActionConfirmedByAX: Bool = false
    private static let interceptorBin: String? = {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        var candidates = ["\(home)/.local/bin/interceptor", "/usr/local/bin/interceptor", "/opt/homebrew/bin/interceptor"]
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                candidates.append("\(dir)/interceptor")
            }
        }
        for p in candidates where FileManager.default.isExecutableFile(atPath: p) { return p }
        return nil
    }()

    // Sends synthetic AppKit-defined app-activation/deactivation strictly to targetPid via postToPid
    // so unfocused AppKit windows (e.g. TextEdit Cmd+A/Cmd+B) route responder-chain actions cleanly
    // WITHOUT changing macOS WindowServer's frontmost app or moving the user's real cursor!
    private func withBackgroundAppFocus(_ body: () -> Void) {
        guard backgroundMode, let pid = targetPid else {
            body()
            return
        }
        let wid = Int(targetWindowID() ?? 0)
        if let act = NSEvent.otherEvent(
            with: .appKitDefined, location: .zero, modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: wid,
            context: nil, subtype: 1, data1: 0, data2: 0
        )?.cgEvent {
            act.postToPid(pid)
            gap(15)
        }
        body()
        gap(20)
        if let deact = NSEvent.otherEvent(
            with: .appKitDefined, location: .zero, modifierFlags: [],
            timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: wid,
            context: nil, subtype: 2, data1: 0, data2: 0
        )?.cgEvent {
            deact.postToPid(pid)
        }
    }

    private func backgroundDoubleClickViaInterceptor(at pt: CGPoint, pid: pid_t, wid: CGWindowID?) -> Bool {
        guard let bin = DesktopHands.interceptorBin else { return false }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: bin)
        var args = ["macos", "click", "\(Int(pt.x.rounded())),\(Int(pt.y.rounded()))", "--double", "--pid", "\(pid)"]
        if let wid { args += ["--window", "\(wid)"] }
        p.arguments = args
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        do {
            try p.run()
            p.waitUntilExit()
            return p.terminationStatus == 0
        } catch {
            return false
        }
    }

    private func backgroundKeysViaInterceptor(_ chord: String, pid: pid_t, wid: CGWindowID?) -> Bool {
        guard let bin = DesktopHands.interceptorBin else { return false }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: bin)
        var args = ["macos", "keys", chord, "--pid", "\(pid)"]
        if let wid { args += ["--window", "\(wid)"] }
        p.arguments = args
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        do {
            try p.run()
            p.waitUntilExit()
            return p.terminationStatus == 0
        } catch {
            return false
        }
    }

    init(area: @escaping () -> CGRect,
         activeRect: (() -> CGRect)? = nil,
         targetPid: pid_t? = nil,
         targetWindowID: @escaping () -> CGWindowID? = { nil },
         backgroundMode: Bool = false,
         dry: Bool = false,
         keepPointer: Bool = false,
         showCursor: Bool = true,
         checkAbort: @escaping () -> Bool = { false }) {
        self.area = area
        self.activeRect = activeRect ?? area
        self.targetPid = targetPid
        self.targetWindowID = targetWindowID
        self.backgroundMode = backgroundMode && (targetPid != nil)
        self.dry = dry
        self.keepPointer = keepPointer && !self.backgroundMode
        self.showCursor = showCursor
        self.checkAbort = checkAbort
        let r = area()
        self.at = CGPoint(x: r.midX, y: r.midY)
        self.src?.localEventsSuppressionInterval = 0
    }

    private func clampToArea(_ p: CGPoint) -> CGPoint {
        let r = area()
        guard r.width > 1 && r.height > 1 else { return p }
        return CGPoint(
            x: min(max(p.x, r.minX), r.maxX - 1.0),
            y: min(max(p.y, r.minY), r.maxY - 1.0)
        )
    }

    private func warpIfNeeded(_ p: CGPoint) {
        // NEVER touch the user's real hardware cursor when running in zero-interference background mode!
        if !backgroundMode {
            CGWarpMouseCursorPosition(p)
            CGAssociateMouseAndMouseCursorPosition(1)
        }
    }

    static func problem(_ s: RilStep) -> String? {
        if case .bad(let t) = s { return "\(t) is not a valid RIL event" }
        guard case .event(let n, let a, let held) = s else { return nil }
        func numbers(_ k: ClosedRange<Int>, _ what: String) -> String? {
            if k.contains(a.count) && a.allSatisfy({ Double($0).map { $0.isFinite && abs($0) < 1e5 } ?? false }) {
                return nil
            }
            return "\(n)!\(a.joined(separator: ",")) is invalid, \(n) takes \(what)"
        }
        if let h = held.first(where: { modifiers[$0.lowercased()] == nil }) {
            return "\(h) is not a modifier key"
        }
        switch n {
        case "click", "right": return a.isEmpty ? nil : numbers(2...2, "X,Y")
        case "middle", "double", "double_click", "triple", "move": return numbers(2...2, "X,Y")
        case "drag", "zoom": return numbers(4...4, "X1,Y1,X2,Y2")
        case "scroll": return (a.count == 1 || a.count == 3) ? numbers(1...3, "N or N,X,Y") : "scroll takes N or N,X,Y"
        case "key", "keydown":
            let expanded = expandKeyArgs(a)
            return expanded.isEmpty ? "\(n) needs a key name" : expanded.first {
                modifiers[$0.lowercased()] == nil && codes[$0.lowercased()] == nil && character($0) == nil
            }.map { "unknown key \($0)" }
        case "keyup":
            return expandKeyArgs(a).first {
                modifiers[$0.lowercased()] == nil && codes[$0.lowercased()] == nil && character($0) == nil
            }.map { "unknown key \($0)" }
        case "mousedown", "mouseup": return a.isEmpty ? nil : numbers(2...2, "X,Y")
        case "type", "answer", "pause", "noop", "wait", "done", "fail", "clear", "unzoom": return nil
        default: return "unknown RIL event \(n)"
        }
    }

    func describe(_ s: RilStep) -> String {
        switch s {
        case .text(let t): return "type \"\(t)\""
        case .bad(let b):  return "BAD(\(b))"
        case .event(let n, let a, let held):
            let modStr = held.isEmpty ? "" : " +\(held.joined(separator: "+"))"
            if let p = mappedPoint(a, 0), ["click", "right", "middle", "double", "double_click", "triple", "move", "mousedown", "mouseup"].contains(n) {
                return "\(n)@(\(Int(p.x.rounded())),\(Int(p.y.rounded())))\(modStr)"
            }
            if (n == "drag" || n == "zoom"), let p0 = mappedPoint(a, 0), let p1 = mappedPoint(a, 2) {
                return "\(n)(\(Int(p0.x.rounded())),\(Int(p0.y.rounded())) -> \(Int(p1.x.rounded())),\(Int(p1.y.rounded())))\(modStr)"
            }
            return "\(n)(\(a.joined(separator: ",")))\(modStr)"
        }
    }

    func perform(_ s: RilStep) {
        lastActionHitSummary = ""
        lastActionStatusTag = ""
        lastActionConfirmedByAX = false
        if dry {
            // Still animate Fairy Orb preview in --dry-run so user can visually inspect Nei-chan's aim!
            if showCursor, case .event(let name, let a, _) = s, let p = mappedPoint(a, 0) {
                FairyCursorOverlay.shared.moveTo(p)
                if name == "click" { FairyCursorOverlay.shared.clickBurst(at: p, style: .left) }
            }
            return
        }
        switch s {
        case .text(let t):
            if showCursor { FairyCursorOverlay.shared.typingPulse(at: at) }
            ensureTargetFocused()
            typeUnicode(t)
        case .bad:
            break
        case .event(let name, let a, let held):
            let savedCursor = (keepPointer && !backgroundMode && !mouseHeld) ? CGEvent(source: nil)?.location : nil
            let f = flags(held).union(heldFlags)
            let body = { self.act(name, a, f) }
            if !held.isEmpty && name != "key" {
                hold(f, body)
            } else {
                body()
            }
            if let savedCursor, !backgroundMode, !mouseHeld,
               ["click", "right", "middle", "double", "double_click", "triple", "drag", "scroll", "mouseup"].contains(name) {
                let settleUs: UInt32 = (name == "double" || name == "double_click" || name == "triple") ? 110_000 : 55_000
                usleep(settleUs)
                CGWarpMouseCursorPosition(savedCursor)
                CGAssociateMouseAndMouseCursorPosition(1)
            }
        }
    }

    func letGo() {
        keyUp([])
        if mouseHeld {
            mouse(.leftMouseUp, .left, 1, heldFlags)
            mouseHeld = false
        }
    }

    private func ensureTargetFocused() {
        guard let pid = targetPid, !backgroundMode else { return }
        DispatchQueue.main.sync {
            if let app = NSRunningApplication(processIdentifier: pid), !app.isActive {
                app.activate(options: [])
            }
        }
        usleep(30_000)
    }

    private func post(_ e: CGEvent?) {
        guard let e else { return }
        e.setIntegerValueField(.eventSourceUserData, value: DesktopHands.mark)
        if backgroundMode, let pid = targetPid {
            // Window-stamped background delivery: NEVER steals user focus or moves hardware cursor!
            if let wid = targetWindowID() {
                let w64 = Int64(wid)
                if let f91 = CGEventField(rawValue: 91) { e.setIntegerValueField(f91, value: w64) }
                if let f92 = CGEventField(rawValue: 92) { e.setIntegerValueField(f92, value: w64) }
                if let f51 = CGEventField(rawValue: 51) { e.setIntegerValueField(f51, value: w64) }
            }
            e.postToPid(pid)
        } else {
            e.post(tap: .cghidEventTap)
        }
    }

    private func gap(_ ms: Double) { usleep(UInt32(ms * 1000)) }

    func mappedPoint(_ a: [String], _ i: Int) -> CGPoint? {
        guard a.count >= i + 2, let x = Double(a[i]), let y = Double(a[i + 1]) else { return nil }
        // Maps 0..999 cleanly through activeRect() (zoomed sub-rect if «zoom!...» active, else full window rect)!
        let r = activeRect()
        let cx = r.minX + min(max(x, 0), units.0) / units.0 * max(1.0, r.width - 1.0)
        let cy = r.minY + min(max(y, 0), units.1) / units.1 * max(1.0, r.height - 1.0)
        return clampToArea(CGPoint(x: cx, y: cy))
    }

    private func mouse(_ t: CGEventType, _ b: CGMouseButton = .left, _ n: Int64 = 1, _ f: CGEventFlags = []) {
        let e = CGEvent(mouseEventSource: src, mouseType: t, mouseCursorPosition: at, mouseButton: b)
        e?.setIntegerValueField(.mouseEventClickState, value: n)
        e?.flags = f
        post(e)
    }

    private func click(_ p: CGPoint?, _ b: CGMouseButton, _ n: Int, _ f: CGEventFlags) {
        let (d, u): (CGEventType, CGEventType) =
            b == .left ? (.leftMouseDown, .leftMouseUp) :
            b == .right ? (.rightMouseDown, .rightMouseUp) :
            (.otherMouseDown, .otherMouseUp)
        if let p {
            at = p
        } else {
            at = clampToArea(at)
        }
        if showCursor {
            let style: FairyCursorOverlay.ClickStyle = (b == .right) ? .right : (n >= 2 ? .doubleClick : .left)
            FairyCursorOverlay.shared.clickBurst(at: at, style: style)
        }

        // Closed-loop AX hit-test at exact target coordinates; in backgroundMode, press native AX buttons/
        // checkboxes/menu-items via AXPress AND open Finder folders/rows via AXOpen (0 focus steal, 0 cursor steal!).
        if let pid = targetPid {
            let preHit = LiveAXGrounder.hitTest(pid: pid, point: at)
            if let hit = preHit {
                lastHitEl = hit.element
                lastActionHitSummary = hit.label.isEmpty ? hit.role : hit.label
                if backgroundMode && b == .left && f.isEmpty {
                    if n == 1 {
                        let axPressRoles: Set<String> = [
                            "AXButton", "AXCheckBox", "AXRadioButton", "AXMenuItem",
                            "AXTab", "AXDisclosureTriangle", "AXLink"
                        ]
                        if axPressRoles.contains(hit.role) && hit.actions.contains(kAXPressAction) {
                            if AXUIElementPerformAction(hit.element, kAXPressAction as CFString) == .success {
                                lastActionConfirmedByAX = true
                                lastActionStatusTag = "PRESSED_OK"
                                return
                            }
                        }
                        // For text inputs in background mode, focus the AX element directly and confirm ready-to-type!
                        if ["AXTextField", "AXSearchField", "AXTextArea", "AXComboBox"].contains(hit.role) {
                            AXUIElementSetAttributeValue(hit.element, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                            lastActionConfirmedByAX = true
                            lastActionStatusTag = "FOCUSED_READY_TO_TYPE"
                        }
                    } else if n >= 2 {
                        // For background double-click (e.g. Finder folders), try strict AXOpen (never AXConfirm no-op!),
                        // then optional background-first Interceptor bridge if installed, else native postToPid!
                        if LiveAXGrounder.performOpenAction(startingAt: hit.element) {
                            lastActionConfirmedByAX = true
                            lastActionStatusTag = "OPENED_OK"
                            return
                        }
                        if n == 2 && backgroundDoubleClickViaInterceptor(at: at, pid: pid, wid: targetWindowID()) {
                            return
                        }
                    }
                }
            }
        }

        withBackgroundAppFocus {
            warpIfNeeded(at)
            mouse(.mouseMoved, .left, 0, f)
            gap(10)
            for k in 1...n {
                if checkAbort() { return }
                mouse(d, b, Int64(k), f)
                gap(12)
                mouse(u, b, Int64(k), f)
                if k < n { gap(35) }
            }
        }
    }

    private func act(_ name: String, _ a: [String], _ f: CGEventFlags) {
        switch name {
        case "click":        click(mappedPoint(a, 0), .left, 1, f)
        case "right":        click(mappedPoint(a, 0), .right, 1, f)
        case "middle":       click(mappedPoint(a, 0), .center, 1, f)
        case "double", "double_click": click(mappedPoint(a, 0), .left, 2, f)
        case "triple":       click(mappedPoint(a, 0), .left, 3, f)
        case "move":
            if let p = mappedPoint(a, 0) {
                if showCursor { FairyCursorOverlay.shared.moveTo(p) }
                if mouseHeld { glide(p, f) } else { at = p; warpIfNeeded(p); mouse(.mouseMoved, .left, 0, f) }
            }
        case "mousedown":
            at = mappedPoint(a, 0) ?? clampToArea(at)
            if showCursor { FairyCursorOverlay.shared.moveTo(at) }
            warpIfNeeded(at); mouse(.mouseMoved, .left, 0, f); gap(4)
            mouse(.leftMouseDown, .left, 1, f)
            mouseHeld = true
        case "mouseup":
            if let p = mappedPoint(a, 0) {
                if showCursor { FairyCursorOverlay.shared.moveTo(p) }
                glide(p, f)
            } else {
                at = clampToArea(at)
            }
            mouse(.leftMouseUp, .left, 1, f)
            mouseHeld = false
        case "drag":
            guard let p = mappedPoint(a, 0), let to = mappedPoint(a, 2) else { return }
            if showCursor { FairyCursorOverlay.shared.dragArc(from: p, to: to) }
            at = p; warpIfNeeded(p); mouse(.mouseMoved, .left, 0, f); gap(5)
            mouse(.leftMouseDown, .left, 1, f); gap(12)
            for k in 1...12 {
                if checkAbort() { break }
                at = CGPoint(x: p.x + (to.x - p.x) * Double(k) / 12.0,
                             y: p.y + (to.y - p.y) * Double(k) / 12.0)
                warpIfNeeded(at)
                mouse(.leftMouseDragged, .left, 1, f)
                gap(5)
            }
            gap(12)
            mouse(.leftMouseUp, .left, 1, f)
        case "scroll":
            guard let n = a.first.flatMap(Double.init) else { return }
            at = mappedPoint(a, 1) ?? clampToArea(at)
            if showCursor { FairyCursorOverlay.shared.moveTo(at, duration: 0.12) }
            warpIfNeeded(at); mouse(.mouseMoved, .left, 0, f); gap(4)
            let lines = Int32(min(max(n * 3.0, -300.0), 300.0))
            let e = CGEvent(scrollWheelEvent2Source: src, units: .line, wheelCount: 1, wheel1: lines, wheel2: 0, wheel3: 0)
            e?.location = at
            e?.flags = f
            post(e)
        case "type":
            if !a.isEmpty {
                if showCursor { FairyCursorOverlay.shared.typingPulse(at: at) }
                ensureTargetFocused()
                typeUnicode(a.joined(separator: ","))
            }
        case "key":
            if showCursor { FairyCursorOverlay.shared.typingPulse(at: at) }
            ensureTargetFocused()
            press(DesktopHands.expandKeyArgs(a))
        case "keydown":
            ensureTargetFocused()
            keyDown(DesktopHands.expandKeyArgs(a))
        case "keyup":
            keyUp(DesktopHands.expandKeyArgs(a))
        case "done", "fail":
            letGo()
        default:
            break
        }
    }

    private func typeUnicode(_ t: String) {
        // In background mode, try zero-focus-steal AXSelectedText insertion into AppKit/WebKit text fields
        // (skipped for Terminal/shell so zsh receives real keystrokes via postToPid!).
        if backgroundMode, let pid = targetPid {
            if LiveAXGrounder.insertTextViaAX(pid: pid, fallbackEl: lastHitEl, text: t) {
                return
            }
        }
        withBackgroundAppFocus {
            for (idx, line) in t.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
                if checkAbort() { return }
                if idx > 0 { tap(CGKeyCode(kVK_Return), []) }
                var u = Array(line.utf16)[...]
                while !u.isEmpty {
                    if checkAbort() { return }
                    var n = min(20, u.count)
                    if n < u.count, UTF16.isLeadSurrogate(u[u.startIndex + n - 1]) { n -= 1 }
                    let chunk = Array(u.prefix(n))
                    u = u.dropFirst(n)
                    for down in [true, false] {
                        let e = CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: down)
                        e?.flags = []
                        if down { e?.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: chunk) }
                        post(e)
                    }
                    gap(2)
                }
            }
        }
    }

    private func glide(_ p: CGPoint, _ f: CGEventFlags) {
        let s = at
        for k in 1...10 {
            if checkAbort() { return }
            at = CGPoint(x: s.x + (p.x - s.x) * Double(k) / 10.0,
                         y: s.y + (p.y - s.y) * Double(k) / 10.0)
            warpIfNeeded(at)
            mouse(.leftMouseDragged, .left, 1, f)
            gap(4)
        }
    }

    private func keyCode(_ x: String) -> CGKeyCode? {
        DesktopHands.codes[x.lowercased()] ?? DesktopHands.character(x)?.0
    }

    private func modifierDown(_ m: CGEventFlags, _ down: Bool) {
        guard let k = DesktopHands.modifierKeys.first(where: { $0.0 == m })?.1 else { return }
        if down { heldFlags.insert(m) } else { heldFlags.remove(m) }
        let e = CGEvent(keyboardEventSource: src, virtualKey: k, keyDown: down)
        e?.type = .flagsChanged
        e?.flags = heldFlags
        post(e)
    }

    private func keyDown(_ a: [String]) {
        for x in a {
            if let m = DesktopHands.modifiers[x.lowercased()] {
                if !heldFlags.contains(m) { modifierDown(m, true) }
                continue
            }
            guard let c = keyCode(x), !heldKeys.contains(where: { $0.1 == c }) else { continue }
            let e = CGEvent(keyboardEventSource: src, virtualKey: c, keyDown: true)
            e?.flags = heldFlags
            post(e)
            heldKeys.append((x.lowercased(), c))
        }
    }

    private func keyUp(_ a: [String]) {
        let all = a.isEmpty
        let kc = a.compactMap { DesktopHands.modifiers[$0.lowercased()] == nil ? keyCode($0) : nil }
        let mods = a.compactMap { DesktopHands.modifiers[$0.lowercased()] }
        for (_, c) in heldKeys.reversed() where all || kc.contains(c) {
            let e = CGEvent(keyboardEventSource: src, virtualKey: c, keyDown: false)
            e?.flags = heldFlags
            post(e)
        }
        heldKeys.removeAll { all || kc.contains($0.1) }
        for (m, _) in DesktopHands.modifierKeys.reversed() where heldFlags.contains(m) && (all || mods.contains(m)) {
            modifierDown(m, false)
        }
    }

    private func tap(_ k: CGKeyCode, _ f: CGEventFlags) {
        hold(f) {
            for down in [true, false] {
                let e = CGEvent(keyboardEventSource: src, virtualKey: k, keyDown: down)
                e?.flags = f
                post(e)
                if down { gap(6) }
            }
        }
    }

    private static let modifierKeys: [(CGEventFlags, CGKeyCode)] = [
        (.maskControl, 59), (.maskAlternate, 58), (.maskShift, 56), (.maskCommand, 55), (.maskSecondaryFn, 63)
    ]

    private func hold(_ f: CGEventFlags, _ body: () -> Void) {
        let m = DesktopHands.modifierKeys.filter { f.contains($0.0) && !heldFlags.contains($0.0) }
        var now = heldFlags
        for (g, k) in m {
            now.insert(g)
            let e = CGEvent(keyboardEventSource: src, virtualKey: k, keyDown: true)
            e?.type = .flagsChanged; e?.flags = now; post(e)
        }
        if !m.isEmpty { gap(2) }
        body()
        for (g, k) in m.reversed() {
            now.remove(g)
            let e = CGEvent(keyboardEventSource: src, virtualKey: k, keyDown: false)
            e?.type = .flagsChanged; e?.flags = now; post(e)
        }
    }

    private func flags(_ k: [String]) -> CGEventFlags {
        var f: CGEventFlags = []
        for x in k { if let m = DesktopHands.modifiers[x.lowercased()] { f.insert(m) } }
        return f
    }

    private func press(_ k: [String]) {
        let f = flags(k).union(heldFlags)
        let hasShortcutMod = !f.intersection([.maskCommand, .maskControl, .maskAlternate]).isEmpty
        let plain = k.filter { DesktopHands.modifiers[$0.lowercased()] == nil }
        // In background mode, route ⌘ shortcuts cleanly via Interceptor's background window-key delivery when installed
        // (zero WindowServer focus steal, full AppKit responder-chain support for Cmd+A/Cmd+B/etc.!), else native postToPid.
        if backgroundMode, let pid = targetPid, f.contains(.maskCommand), plain.count == 1, plain[0].count == 1 {
            var parts: [String] = ["Meta"]
            if f.contains(.maskControl)   { parts.append("Control") }
            if f.contains(.maskAlternate) { parts.append("Alt") }
            if f.contains(.maskShift)     { parts.append("Shift") }
            parts.append(plain[0].uppercased())
            if backgroundKeysViaInterceptor(parts.joined(separator: "+"), pid: pid, wid: targetWindowID()) {
                lastActionConfirmedByAX = true
                lastActionStatusTag = "SHORTCUT_OK"
                return
            }
        }
        withBackgroundAppFocus {
            for x in plain {
                if let c = DesktopHands.codes[x.lowercased()] {
                    tap(c, f)
                } else if hasShortcutMod && x.count == 1 && (x.first?.isLetter ?? false),
                          let (c, _) = DesktopHands.character(x.lowercased()) {
                    // Never silently inject .maskShift for capitalized shortcuts like key!cmd+A / key!cmd+B!
                    tap(c, f)
                } else if let (c, shift) = DesktopHands.character(x) {
                    tap(c, shift ? f.union(.maskShift) : f)
                } else {
                    typeUnicode(x)
                }
            }
        }
    }

    static func expandKeyArgs(_ a: [String]) -> [String] {
        var out: [String] = []
        for raw in a {
            if raw.count > 1 && raw.contains("+") {
                // Preserve literal "+" at the end of a chord like "cmd++" -> ["cmd", "plus"]
                let norm = raw.hasSuffix("++") ? String(raw.dropLast(2)) + "+plus" : raw
                for part in norm.split(separator: "+") {
                    let s = part.trimmingCharacters(in: .whitespaces)
                    if !s.isEmpty { out.append(s) }
                }
            } else {
                out.append(raw)
            }
        }
        return out
    }

    static let modifiers: [String: CGEventFlags] = [
        "ctrl": .maskControl, "control": .maskControl, "control_l": .maskControl,
        "shift": .maskShift, "shift_l": .maskShift,
        "alt": .maskAlternate, "alt_l": .maskAlternate, "option": .maskAlternate,
        "cmd": .maskCommand, "command": .maskCommand, "super": .maskCommand, "super_l": .maskCommand, "win": .maskCommand, "meta": .maskCommand,
        "fn": .maskSecondaryFn
    ]

    static let codes: [String: CGKeyCode] = [
        "return": 36, "enter": 36, "kp_enter": 76, "tab": 48, "space": 49,
        "backspace": 51, "delete": 117, "forwarddelete": 117,
        "escape": 53, "esc": 53,
        "left": 123, "right": 124, "down": 125, "up": 126,
        "home": 115, "end": 119, "page_up": 116, "pageup": 116, "page_down": 121, "pagedown": 121,
        "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97,
        "f7": 98, "f8": 100, "f9": 101, "f10": 109, "f11": 103, "f12": 111
    ]

    static let names: [String: String] = [
        "minus": "-", "hyphen": "-", "plus": "+", "equal": "=", "equals": "=", "underscore": "_",
        "period": ".", "dot": ".", "comma": ",", "slash": "/", "backslash": "\\",
        "semicolon": ";", "colon": ":", "apostrophe": "'", "quote": "'", "quotedbl": "\"",
        "grave": "`", "backtick": "`", "asciitilde": "~", "tilde": "~",
        "bracketleft": "[", "bracketright": "]", "braceleft": "{", "braceright": "}",
        "parenleft": "(", "parenright": ")", "asterisk": "*", "ampersand": "&",
        "percent": "%", "dollar": "$", "numbersign": "#", "at": "@", "exclam": "!",
        "question": "?", "less": "<", "greater": ">", "bar": "|", "pipe": "|", "asciicircum": "^"
    ]

    static func character(_ key: String) -> (CGKeyCode, Bool)? {
        let s = names[key.lowercased()] ?? key
        layoutLock.lock(); defer { layoutLock.unlock() }
        return s.count == 1 ? layout[s] ?? layout[s.lowercased()].map { ($0.0, true) } : nil
    }

    nonisolated(unsafe) private static var layout: [String: (CGKeyCode, Bool)] = [:]
    private static let layoutLock = NSLock()

    @MainActor static func readLayout() {
        var t: [String: (CGKeyCode, Bool)] = [:]
        if let src = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue(),
           let p = TISGetInputSourceProperty(src, kTISPropertyUnicodeKeyLayoutData) {
            let d = Unmanaged<CFData>.fromOpaque(p).takeUnretainedValue() as Data
            let kind = UInt32(LMGetKbdType())
            d.withUnsafeBytes { b in
                let l = b.bindMemory(to: UCKeyboardLayout.self).baseAddress!
                for shift in [false, true] {
                    for k in 0..<UInt16(51) {
                        var dead: UInt32 = 0, n = 0, c = [UniChar](repeating: 0, count: 4)
                        if UCKeyTranslate(l, k, UInt16(kUCKeyActionDown), shift ? 2 : 0, kind,
                                          OptionBits(kUCKeyTranslateNoDeadKeysBit), &dead, 4, &n, &c) == noErr, n == 1 {
                            let s = String(utf16CodeUnits: c, count: 1)
                            if t[s] == nil { t[s] = (k, shift) }
                        }
                    }
                }
            }
        }
        layoutLock.lock(); layout = t; layoutLock.unlock()
    }
}

// MARK: - Live Hybrid AX Grounder (Zero-Popup, ~3-8 ms CPU, Exact 0..999 Control Centers)

final class LiveAXGrounder {
    private static func attr(_ el: AXUIElement, _ name: String) -> AnyObject? {
        var val: AnyObject?
        return AXUIElementCopyAttributeValue(el, name as CFString, &val) == .success ? val : nil
    }
    private static func str(_ el: AXUIElement, _ name: String) -> String {
        (attr(el, name) as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    }
    private static func pt(_ el: AXUIElement, _ name: String) -> CGPoint? {
        guard let v = attr(el, name), CFGetTypeID(v) == AXValueGetTypeID() else { return nil }
        var p = CGPoint.zero
        return AXValueGetValue(v as! AXValue, .cgPoint, &p) ? p : nil
    }
    private static func sz(_ el: AXUIElement, _ name: String) -> CGSize? {
        guard let v = attr(el, name), CFGetTypeID(v) == AXValueGetTypeID() else { return nil }
        var s = CGSize.zero
        return AXValueGetValue(v as! AXValue, .cgSize, &s) ? s : nil
    }
    private static func firstChildLabel(_ el: AXUIElement, depth: Int = 0) -> String {
        if depth > 3 { return "" }
        if let ch = attr(el, kAXChildrenAttribute) as? [AXUIElement] {
            for c in ch {
                let s = str(c, kAXTitleAttribute)
                if !s.isEmpty { return s }
                let v = str(c, kAXValueAttribute)
                if !v.isEmpty { return v }
                let d = str(c, kAXDescriptionAttribute)
                if !d.isEmpty { return d }
                let sub = firstChildLabel(c, depth: depth + 1)
                if !sub.isEmpty { return sub }
            }
        }
        return ""
    }

    struct HitInfo {
        let element: AXUIElement
        let role: String
        let label: String
        let value: String
        let focused: Bool
        let actions: Set<String>
        var shortSummary: String {
            let lbl = label.isEmpty ? role : "\(role):\"\(label)\""
            if !value.isEmpty && value.count <= 20 && value != label {
                return "\(lbl)[val=\(value)]"
            }
            return lbl
        }
    }

    static func hitTest(pid: pid_t, point: CGPoint) -> HitInfo? {
        guard AXIsProcessTrusted() else { return nil }
        let appEl = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(appEl, 0.15)
        var outEl: AXUIElement?
        let err = AXUIElementCopyElementAtPosition(appEl, Float(point.x), Float(point.y), &outEl)
        guard err == .success, let el = outEl else { return nil }
        let role = str(el, kAXRoleAttribute)
        var label = str(el, kAXTitleAttribute)
        if label.isEmpty { label = str(el, "AXFilename") }
        if label.isEmpty { label = str(el, kAXDescriptionAttribute) }
        if label.isEmpty { label = str(el, "AXPlaceholderValue") }
        if label.count > 26 { label = String(label.prefix(26)) }
        let valAny = attr(el, kAXValueAttribute)
        let valStr: String = {
            if let s = valAny as? String { return s.replacingOccurrences(of: "\n", with: " ").trimmingCharacters(in: .whitespacesAndNewlines) }
            if let n = valAny as? NSNumber { return n.stringValue }
            return ""
        }()
        let focused = (attr(el, kAXFocusedAttribute) as? Bool) ?? false
        var actArr: CFArray?
        var actions: Set<String> = []
        if AXUIElementCopyActionNames(el, &actArr) == .success, let list = actArr as? [String] {
            actions = Set(list)
        }
        return HitInfo(element: el, role: role, label: label, value: String(valStr.prefix(32)), focused: focused, actions: actions)
    }

    static func performOpenAction(startingAt startEl: AXUIElement) -> Bool {
        var cur: AXUIElement? = startEl
        for _ in 0..<3 {
            guard let el = cur else { break }
            var actArr: CFArray?
            if AXUIElementCopyActionNames(el, &actArr) == .success, let list = actArr as? [String] {
                if list.contains("AXOpen") {
                    if AXUIElementPerformAction(el, "AXOpen" as CFString) == .success { return true }
                }
            }
            if let p = attr(el, kAXParentAttribute) {
                cur = (p as! AXUIElement)
            } else {
                break
            }
        }
        return false
    }

    static func insertTextViaAX(pid: pid_t, fallbackEl: AXUIElement?, text: String) -> Bool {
        guard AXIsProcessTrusted(), !text.contains("\n") else { return false }
        let appEl = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(appEl, 0.15)
        var target: AXUIElement? = nil
        if let f = attr(appEl, kAXFocusedUIElementAttribute) {
            target = (f as! AXUIElement)
        } else {
            target = fallbackEl
        }
        guard let el = target else { return false }
        let role = str(el, kAXRoleAttribute)
        guard ["AXTextField", "AXSearchField", "AXTextArea", "AXComboBox"].contains(role) else { return false }
        let desc = str(el, kAXDescriptionAttribute).lowercased()
        if desc == "shell" || desc.contains("terminal") { return false } // Always deliver real keystrokes to shells
        // AXSelectedTextAttribute inserts cleanly at the caret in background AppKit/WebKit fields with zero focus steal!
        if AXUIElementSetAttributeValue(el, kAXSelectedTextAttribute as CFString, text as CFTypeRef) == .success {
            return true
        }
        // Fallback for unfocused empty AXTextArea (e.g. TextEdit): write kAXValueAttribute directly + place caret at end!
        let curVal = (attr(el, kAXValueAttribute) as? String) ?? ""
        if curVal.isEmpty {
            if AXUIElementSetAttributeValue(el, kAXValueAttribute as CFString, text as CFTypeRef) == .success {
                var endRng = CFRange(location: (text as NSString).length, length: 0)
                if let rv = AXValueCreate(.cfRange, &endRng) {
                    AXUIElementSetAttributeValue(el, kAXSelectedTextRangeAttribute as CFString, rv)
                }
                return true
            }
        }
        return false
    }

    static func invokeMenuShortcut(pid: pid_t, keyChar: String, flags: CGEventFlags, fallbackEl: AXUIElement? = nil) -> Bool {
        guard AXIsProcessTrusted(), flags.contains(.maskCommand), keyChar.count == 1 else { return false }
        let wantChar = keyChar.uppercased()
        var wantMod = 0
        if flags.contains(.maskShift)     { wantMod |= 1 }
        if flags.contains(.maskAlternate) { wantMod |= 2 }
        if flags.contains(.maskControl)   { wantMod |= 4 }

        let appEl = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(appEl, 0.20)

        // For Cmd+A (Select All) in background AppKit text areas, also explicitly select the full range via AX!
        if wantChar == "A" && wantMod == 0 {
            let textEl: AXUIElement? = (attr(appEl, kAXFocusedUIElementAttribute) as! AXUIElement?) ?? fallbackEl
            if let el = textEl {
                let role = str(el, kAXRoleAttribute)
                if ["AXTextField", "AXSearchField", "AXTextArea", "AXComboBox"].contains(role) {
                    let curVal = (attr(el, kAXValueAttribute) as? String) ?? ""
                    let len = (curVal as NSString).length
                    if len > 0 {
                        var allRng = CFRange(location: 0, length: len)
                        if let rv = AXValueCreate(.cfRange, &allRng),
                           AXUIElementSetAttributeValue(el, kAXSelectedTextRangeAttribute as CFString, rv) == .success {
                            return true
                        }
                    }
                }
            }
        }

        guard let mb = attr(appEl, kAXMenuBarAttribute) else { return false }
        let menuBar = (mb as! AXUIElement)

        var queue: [(el: AXUIElement, depth: Int)] = [(menuBar, 0)]
        var head = 0
        var visited = 0
        while head < queue.count && visited < 800 {
            let cur = queue[head]; head += 1
            if cur.depth > 5 { continue }
            visited += 1
            let role = str(cur.el, kAXRoleAttribute)
            if role == "AXMenuItem" {
                let cmdChar = str(cur.el, "AXMenuItemCmdChar").uppercased()
                if cmdChar == wantChar {
                    let cmdMod = (attr(cur.el, "AXMenuItemCmdModifiers") as? NSNumber)?.intValue ?? 0
                    let enabled = (attr(cur.el, kAXEnabledAttribute) as? Bool) ?? true
                    if enabled && cmdMod == wantMod {
                        if AXUIElementPerformAction(cur.el, kAXPressAction as CFString) == .success {
                            return true
                        }
                    }
                }
            }
            if let ch = attr(cur.el, kAXChildrenAttribute) as? [AXUIElement] {
                for c in ch { queue.append((c, cur.depth + 1)) }
            }
        }
        return false
    }

    struct LabelTarget {
        let x: Int
        let y: Int
        let rect: CGRect // normalized 0..999 box
        let label: String
    }

    struct SnapshotResult {
        let stateLine: String        // Live readouts + window title (placed right before Next: for max recency!)
        let shortState: String       // Compact key readout value for state-transition history (e.g. "546" or "nei-chan-target")
        let uiLine: String           // Task-filtered clickable UI["label"@(X,Y) ...]
        let liveFrame: CGRect?       // Current AXWindow frame so eyes.area stays synced on window move/resize
        let coordsToLabel: [LabelTarget]
        let hasTaskMatch: Bool
    }

    static func extractTaskTerms(_ taskHint: String) -> Set<String> {
        let stopWords: Set<String> = ["the", "and", "for", "with", "that", "this", "from", "into", "then", "once", "until", "click", "double", "type", "press", "using", "output", "call", "wait", "your", "when", "what", "visible", "screen", "window", "button", "buttons", "field", "input", "area", "scroll", "down", "inside", "named", "exact", "show", "shown", "page", "command"]
        let rawWords = taskHint.lowercased().components(separatedBy: CharacterSet.alphanumerics.inverted)
        var taskTerms: Set<String> = Set(rawWords.filter { $0.count >= 2 && !stopWords.contains($0) })
        for ch in taskHint {
            if ch.isNumber { taskTerms.insert(String(ch)) }
        }
        if taskHint.contains("*") || taskHint.contains("×") || taskHint.lowercased().contains("multiply") {
            taskTerms.formUnion(["multiply", "×", "x", "times"])
        }
        if taskHint.contains("+") || taskHint.lowercased().contains("add") { taskTerms.formUnion(["add", "+"]) }
        if taskHint.contains("-") || taskHint.lowercased().contains("subtract") { taskTerms.formUnion(["subtract", "-", "−"]) }
        if taskHint.contains("/") || taskHint.contains("÷") || taskHint.lowercased().contains("divide") { taskTerms.formUnion(["divide", "÷"]) }
        if taskHint.contains("=") || taskHint.lowercased().contains("equal") { taskTerms.formUnion(["equals", "="]) }
        return taskTerms
    }

    static func snapshot(pid: pid_t, area: CGRect, zoomRect: CGRect? = nil, taskHint: String = "", maxItems: Int = 18, checkAbort: () -> Bool = { false }) -> SnapshotResult {
        let empty = SnapshotResult(stateLine: "", shortState: "", uiLine: "", liveFrame: nil, coordsToLabel: [], hasTaskMatch: false)
        guard AXIsProcessTrusted(), area.width > 10, area.height > 10 else { return empty }
        let appEl = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(appEl, 0.20) // Never block worker thread on a hung app!
        guard let wins = attr(appEl, kAXWindowsAttribute) as? [AXUIElement], !wins.isEmpty else { return empty }

        // Match exact AXWindow closest to captured SCWindow rect (only adopt liveFrame if truly the same window!)
        var bestWin = wins[0]
        var bestDist = Double.greatestFiniteMagnitude
        var bestRect: CGRect? = nil
        for w in wins {
            if let p = pt(w, kAXPositionAttribute), let s = sz(w, kAXSizeAttribute) {
                let d = hypot(p.x - area.minX, p.y - area.minY) + hypot(s.width - area.width, s.height - area.height)
                if d < bestDist {
                    bestDist = d
                    bestWin = w
                    if s.width >= 80 && s.height >= 80 && d < 120.0 {
                        bestRect = CGRect(origin: p, size: s)
                    }
                }
            }
        }
        // When foveated «zoom!...» is active, project AX controls into zoomed 0..999 coordinates!
        let effArea = zoomRect ?? (bestRect ?? area)

        // Tokenize task keywords for relevance scoring (keeps AX suffix compact <80 tokens!)
        let taskTerms = extractTaskTerms(taskHint)

        let winTitle = str(bestWin, kAXTitleAttribute)
        var readouts: [String] = []
        struct Cand { let score: Int; let matchedTask: Bool; let order: Int; let entry: String; let target: LabelTarget }
        var cands: [Cand] = []
        var seen: Set<String> = []
        var visited = 0

        let interactiveRoles: Set<String> = [
            "AXButton", "AXCheckBox", "AXRadioButton", "AXTextField", "AXSearchField",
            "AXTextArea", "AXComboBox", "AXPopUpButton", "AXMenuButton", "AXMenuItem",
            "AXLink", "AXRow", "AXOutlineRow", "AXCell", "AXTab", "AXDisclosureTriangle"
        ]
        let chromeNoiseSet: Set<String> = [
            "close", "minimize", "zoom", "full screen", "sidebar", "back", "forward",
            "share", "new tab", "show tab overview"
        ]

        // Breadth-first traversal including open AXSheets, overlapping floating dialogs/popovers,
        // and open AXMenus (right-click context menus & popup dropdowns!) so modal/menu items are grounded!
        var queue: [(el: AXUIElement, depth: Int, inWeb: Bool, bonus: Int)] = [(bestWin, 0, false, 0)]
        if let sheets = attr(bestWin, "AXSheets") as? [AXUIElement] {
            for sh in sheets { queue.append((sh, 1, false, 8)) }
        }
        for w in wins {
            let sub = str(w, kAXSubroleAttribute)
            if sub == "AXDialog" || sub == "AXSystemDialog" || sub == "AXFloatingWindow" || sub == "AXSheet" {
                if let p = pt(w, kAXPositionAttribute), let s = sz(w, kAXSizeAttribute) {
                    if CGRect(origin: p, size: s).intersects(effArea) {
                        queue.append((w, 1, false, 8))
                    }
                }
            }
        }
        if let appKids = attr(appEl, kAXChildrenAttribute) as? [AXUIElement] {
            for k in appKids where str(k, kAXRoleAttribute) == "AXMenu" {
                queue.append((k, 1, false, 10))
            }
        }
        var qHead = 0
        while qHead < queue.count && visited < 1200 {
            if checkAbort() { break }
            let item = queue[qHead]; qHead += 1
            let el = item.el
            let depth = item.depth
            let inWeb = item.inWeb
            let itemBonus = item.bonus
            if depth > (inWeb ? 18 : 14) { continue }
            visited += 1
            let role = str(el, kAXRoleAttribute)
            let nowInWeb = inWeb || role == "AXWebArea"

            if role == "AXStaticText" && readouts.count < 3 {
                let d = str(el, kAXDescriptionAttribute)
                let v = str(el, kAXValueAttribute)
                if !v.isEmpty && v.count <= 48 {
                    let cleanV = v.replacingOccurrences(of: "\"", with: "'").replacingOccurrences(of: "\n", with: " ")
                    if !d.isEmpty {
                        let cleanD = d.replacingOccurrences(of: "\"", with: "'")
                        readouts.append("\(cleanD)=\"\(cleanV)\"")
                    } else if cleanV.count >= 2 && cleanV != winTitle && readouts.count < 2 {
                        readouts.append("txt=\"\(cleanV)\"")
                    }
                }
            }
            // Capture compact trailing text for Terminal shells AND general AXTextArea documents (TextEdit/Notes/editors!)
            if role == "AXTextArea" && readouts.count < 3 {
                let d = str(el, kAXDescriptionAttribute).lowercased()
                let v = (attr(el, kAXValueAttribute) as? String) ?? ""
                let nonEmpty = v.split(separator: "\n", omittingEmptySubsequences: true)
                    .map { $0.trimmingCharacters(in: .whitespaces) }
                    .filter { !$0.isEmpty && !$0.hasPrefix("░") && !$0.hasPrefix("❯") && !$0.hasPrefix("$") }
                if !nonEmpty.isEmpty {
                    let tail = nonEmpty.suffix(3).joined(separator: " | ")
                    let clipped = tail.count > 96 ? String(tail.suffix(96)) : tail
                    let tag = (d == "shell" || d.contains("terminal")) ? "tail" : "doc"
                    readouts.append("\(tag)=\"\(clipped.replacingOccurrences(of: "\"", with: "'"))\"")
                }
            }

            let isFinderIcon = (role == "AXGroup" || role == "AXImage") && !str(el, "AXFilename").isEmpty
            if (interactiveRoles.contains(role) || isFinderIcon),
               let p = pt(el, kAXPositionAttribute), let s = sz(el, kAXSizeAttribute),
               s.width >= 6 && s.height >= 6 {
                let cx = p.x + s.width * 0.5
                let cy = p.y + s.height * 0.5
                if cx >= effArea.minX && cx <= effArea.maxX && cy >= effArea.minY && cy <= effArea.maxY {
                    var label = str(el, kAXTitleAttribute)
                    if label.isEmpty { label = str(el, "AXFilename") }
                    if label.isEmpty { label = str(el, kAXDescriptionAttribute) }
                    if label.isEmpty && (role == "AXTextField" || role == "AXSearchField") {
                        label = str(el, "AXPlaceholderValue")
                    }
                    if label.isEmpty && (role == "AXRow" || role == "AXOutlineRow" || role == "AXCell") {
                        label = firstChildLabel(el)
                    }
                    let low = label.lowercased()
                    let explicitlyRequested = taskTerms.contains(where: { low == $0 || ($0.count >= 3 && low.contains($0)) })
                    let isChromeNoise = !explicitlyRequested && (
                        chromeNoiseSet.contains(low) ||
                        low.contains("smart search") || low.contains("address and search")
                    )
                    if !label.isEmpty && !isChromeNoise {
                        let invW = 999.0 / max(1.0, effArea.width - 1.0)
                        let invH = 999.0 / max(1.0, effArea.height - 1.0)
                        let nx = Int(min(999, max(0, ((cx - effArea.minX) * invW).rounded())))
                        let ny = Int(min(999, max(0, ((cy - effArea.minY) * invH).rounded())))
                        let nRect = CGRect(
                            x: max(0.0, (p.x - effArea.minX) * invW),
                            y: max(0.0, (p.y - effArea.minY) * invH),
                            width: min(999.0, s.width * invW),
                            height: min(999.0, s.height * invH)
                        )
                        let clean = label.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "\"", with: "'")
                        let clipped = clean.count > 26 ? String(clean.prefix(26)) : clean
                        let entry = "\"\(clipped)\"@(\(nx),\(ny))"
                        if !seen.contains(entry) {
                            seen.insert(entry)
                            var score = 1 + itemBonus // Keep visible controls & open menus/sheets discoverable!
                            var matchedTask = false
                            for term in taskTerms {
                                if low == term { score += 12; matchedTask = true }
                                else if term.count >= 2 && low.contains(term) { score += 6; matchedTask = true }
                            }
                            if role == "AXSearchField" || role == "AXTextField" || role == "AXTextArea" { score += 3 }
                            if isFinderIcon || role == "AXRow" || role == "AXOutlineRow" { score += 2 }
                            let tgt = LabelTarget(x: nx, y: ny, rect: nRect, label: clipped)
                            cands.append(Cand(score: score, matchedTask: matchedTask, order: cands.count, entry: entry, target: tgt))
                        }
                    }
                }
            }

            if let ch = attr(el, kAXChildrenAttribute) as? [AXUIElement] {
                for c in ch { queue.append((c, depth + 1, nowInWeb, itemBonus)) }
            }
        }

        cands.sort { ($0.score != $1.score) ? ($0.score > $1.score) : ($0.order < $1.order) }
        let topCands = Array(cands.prefix(maxItems))

        var stateParts: [String] = []
        if !winTitle.isEmpty {
            let ct = winTitle.count > 44 ? String(winTitle.prefix(44)) : winTitle
            stateParts.append("Win:\"\(ct)\"")
        }
        stateParts.append(contentsOf: readouts)
        let stateLine = stateParts.isEmpty ? "" : "State: " + stateParts.joined(separator: " ")
        let shortState: String = {
            if let first = readouts.first {
                return first.count > 28 ? String(first.prefix(28)) : first
            }
            return winTitle.count > 24 ? String(winTitle.prefix(24)) : winTitle
        }()

        // Assemble UI[...] by whole entries ONLY (never slice mid-coordinate!)
        var uiEntries: [String] = []
        var uiLen = 0
        for c in topCands {
            let addLen = (uiEntries.isEmpty ? 0 : 1) + c.entry.count
            if uiLen + addLen > 320 { break }
            uiEntries.append(c.entry)
            uiLen += addLen
        }
        let uiLine = uiEntries.isEmpty ? "" : "UI[\(uiEntries.joined(separator: " "))]"
        return SnapshotResult(
            stateLine: stateLine,
            shortState: shortState,
            uiLine: uiLine,
            liveFrame: bestRect,
            coordsToLabel: topCands.map { $0.target },
            hasTaskMatch: topCands.contains(where: { $0.matchedTask })
        )
    }

    static func nearestLabel(_ c2l: [LabelTarget], rx: Double, ry: Double) -> String? {
        let pt = CGPoint(x: rx, y: ry)
        var best: (d: Double, label: String)?
        for item in c2l {
            let expanded = item.rect.insetBy(dx: -12.0, dy: -12.0)
            if expanded.contains(pt) {
                let d = hypot(Double(item.x) - rx, Double(item.y) - ry)
                if best == nil || d < best!.d { best = (d, item.label) }
            }
        }
        return best?.label
    }
}

// MARK: - Live ScreenCaptureKit Eyes (Window OR Display, Hardware MSR_ASE_CORE + ROI Histogram)

final class DesktopEyes: NSObject, SCStreamOutput, SCStreamDelegate {
    private(set) var w: Int
    private(set) var h: Int
    private var stream: SCStream?
    private var streamCfg: SCStreamConfiguration?
    private var isWindowCapture = false
    private var pidInclusiveCapture = false
    private var hdrCapture = false
    private var displayOrigin: CGPoint = .zero
    private var displaySize: CGSize = .zero
    private let q = DispatchQueue(label: "flashcua.desktop.eyes", qos: .userInteractive)
    private let cond = NSCondition()
    private let metaLock = NSLock()
    private var scratchBGRA: [UInt8]
    private var scratchRGB: [UInt8]
    private var scratchHist = [UInt32](repeating: 0, count: 384)
    private var latestRGB: [UInt8]
    private var prevRGB: [UInt8]
    private var latestHist = [UInt32](repeating: 0, count: 384)
    private var prevHist   = [UInt32](repeating: 0, count: 384)
    private var lastPB: CVPixelBuffer?
    private var latestPB: CVPixelBuffer? // Zero-copy ARC ref to full-res native SCK buffer for 0%-GPU OCR fallback!
    private var hasHwHist = false
    private(set) var hwMsrActive = false
    private var _hwAseActive = false
    var hwAseActive: Bool { metaLock.lock(); defer { metaLock.unlock() }; return _hwAseActive }
    private var msrCtx: OpaquePointer?
    private var _roiNorm: (x: Int, y: Int, w: Int, h: Int)? = nil
    var roiNorm: (x: Int, y: Int, w: Int, h: Int)? {
        get { metaLock.lock(); defer { metaLock.unlock() }; return _roiNorm }
        set { metaLock.lock(); _roiNorm = newValue; metaLock.unlock() }
    }
    private var _zoomNormRect: CGRect? = nil // Normalized 0..999 foveated MSR_ASE_CORE crop-zoom box!
    var zoomNormRect: CGRect? {
        get { metaLock.lock(); defer { metaLock.unlock() }; return _zoomNormRect }
        set { metaLock.lock(); _zoomNormRect = newValue; metaLock.unlock() }
    }
    private var frameSeq: Int = 0
    private var frameTimeMs: Double = 0.0
    private var _area: CGRect = .zero
    var area: CGRect {
        get { metaLock.lock(); defer { metaLock.unlock() }; return _area }
        set { metaLock.lock(); _area = newValue; metaLock.unlock() }
    }
    var targetLabel: String = ""
    var targetPid: pid_t? = nil
    var targetWindowID: CGWindowID? = nil

    func activeCaptureCGRect() -> CGRect {
        let base = area
        guard let z = zoomNormRect else { return base }
        return CGRect(
            x: base.minX + (z.minX / 999.0) * base.width,
            y: base.minY + (z.minY / 999.0) * base.height,
            width: max(8.0, (z.width / 999.0) * base.width),
            height: max(8.0, (z.height / 999.0) * base.height)
        )
    }

    init(w: Int, h: Int, enableMsr: Bool = true, hdrCapture: Bool = false,
         transformMode: Int = 0, colorRemap: Int = 0, pixelAveraging: Bool = false) {
        self.w = w
        self.h = h
        self.hdrCapture = hdrCapture
        self.scratchBGRA = [UInt8](repeating: 0, count: w * h * 4)
        self.scratchRGB = [UInt8](repeating: 0, count: w * h * 3)
        self.latestRGB = [UInt8](repeating: 0, count: w * h * 3)
        self.prevRGB = [UInt8](repeating: 0, count: w * h * 3)
        self.msrCtx = enableMsr ? fcua_msr_create() : nil
        if let ctx = self.msrCtx {
            fcua_msr_set_preprocess(ctx, Int32(transformMode), Int32(colorRemap), pixelAveraging)
        }
        self.hwMsrActive = (self.msrCtx != nil)
    }

    deinit {
        stopSync()
    }

    private func convertPixelBuffer(_ pb: CVPixelBuffer, dstW: Int, dstH: Int,
                                    outRGB: inout [UInt8], outBGRA: inout [UInt8], outHist: inout [UInt32]) -> (usedAse: Bool, hasHist: Bool) {
        let srcW = CVPixelBufferGetWidth(pb)
        let srcH = CVPixelBufferGetHeight(pb)
        if outRGB.count != dstW * dstH * 3 { outRGB = [UInt8](repeating: 0, count: dstW * dstH * 3) }
        if outBGRA.count != dstW * dstH * 4 { outBGRA = [UInt8](repeating: 0, count: dstW * dstH * 4) }

        var cropX = 0, cropY = 0, cropW = 0, cropH = 0
        if let z = zoomNormRect {
            cropX = max(0, min(srcW - 32, Int((z.minX / 999.0 * Double(srcW)).rounded())))
            cropY = max(0, min(srcH - 32, Int((z.minY / 999.0 * Double(srcH)).rounded())))
            cropW = max(32, min(srcW - cropX, Int((z.width / 999.0 * Double(srcW)).rounded())))
            cropH = max(32, min(srcH - cropY, Int((z.height / 999.0 * Double(srcH)).rounded())))
        }

        var didHwMsr = false
        var usedAse = false
        var histOk = false
        if let ctx = msrCtx, let surf = CVPixelBufferGetIOSurface(pb)?.takeUnretainedValue() {
            var rx = 0, ry = 0, rw = 0, rh = 0
            if let rn = roiNorm {
                // IosaColorManager HistogramOffsetX/Y/Width/Height operates in post-scaler OUTPUT (dstW x dstH) coords!
                rx = Int(Double(rn.x) / 999.0 * Double(dstW))
                ry = Int(Double(rn.y) / 999.0 * Double(dstH))
                rw = max(2, Int(Double(rn.w) / 999.0 * Double(dstW)))
                rh = max(2, Int(Double(rn.h) / 999.0 * Double(dstH)))
            }
            let rc: Int32 = outRGB.withUnsafeMutableBufferPointer { rgbBuf in
                outHist.withUnsafeMutableBufferPointer { histBuf in
                    fcua_msr_crop_scale_bgra_to_rgb_and_hist(
                        ctx, surf,
                        Int32(cropX), Int32(cropY), Int32(cropW), Int32(cropH),
                        Int32(dstW), Int32(dstH),
                        Int32(rx), Int32(ry), Int32(rw), Int32(rh),
                        rgbBuf.baseAddress, histBuf.baseAddress, &usedAse
                    )
                }
            }
            if rc == 0 {
                didHwMsr = true
                histOk = outHist.contains(where: { $0 != 0 })
            }
        }
        if !didHwMsr {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let srcStride = CVPixelBufferGetBytesPerRow(pb)
                let effX = (cropW >= 32 && cropH >= 32) ? cropX : 0
                let effY = (cropW >= 32 && cropH >= 32) ? cropY : 0
                let effW = (cropW >= 32 && cropH >= 32) ? cropW : srcW
                let effH = (cropW >= 32 && cropH >= 32) ? cropH : srcH
                let cropPtr = base.advanced(by: effY * srcStride + effX * 4)
                outBGRA.withUnsafeMutableBufferPointer { dstB in
                    var srcBuf = vImage_Buffer(data: cropPtr, height: vImagePixelCount(effH), width: vImagePixelCount(effW), rowBytes: srcStride)
                    var dstBuf = vImage_Buffer(data: dstB.baseAddress!, height: vImagePixelCount(dstH), width: vImagePixelCount(dstW), rowBytes: dstW * 4)
                    vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageNoFlags))

                    outRGB.withUnsafeMutableBufferPointer { rgbBuf in
                        var outRGBBuf = vImage_Buffer(data: rgbBuf.baseAddress!, height: vImagePixelCount(dstH), width: vImagePixelCount(dstW), rowBytes: dstW * 3)
                        vImageConvert_BGRA8888toRGB888(&dstBuf, &outRGBBuf, vImage_Flags(kvImageNoFlags))
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
            histOk = false
        }
        return (usedAse, histOk)
    }

    func setZoomNormRect(_ newZoom: CGRect?) {
        // Immediately re-crop/upscale retained lastPB via MSR_ASE_CORE so static windows zoom in <1 ms!
        q.sync {
            self.zoomNormRect = newZoom
            guard let pb = self.lastPB else { return }
            let r = self.convertPixelBuffer(pb, dstW: self.w, dstH: self.h,
                                            outRGB: &self.scratchRGB, outBGRA: &self.scratchBGRA, outHist: &self.scratchHist)
            self.cond.lock()
            self.latestRGB = self.scratchRGB
            self.prevRGB = self.scratchRGB
            self.latestPB = pb
            self.latestHist = self.scratchHist
            self.prevHist = self.scratchHist
            self.hasHwHist = r.hasHist
            self.frameTimeMs = Clock.ms()
            if self.frameSeq == 0 { self.frameSeq = 1 }
            self.cond.broadcast()
            self.cond.unlock()
            self.metaLock.lock(); self._hwAseActive = r.usedAse; self.metaLock.unlock()
        }
    }

    func setOutputSize(w newW: Int, h newH: Int) {
        // Rescale retained lastPB immediately on serial queue q so static windows NEVER timeout after adaptive zoom!
        q.sync {
            if self.w == newW && self.h == newH { return }
            self.w = newW
            self.h = newH
            self.scratchBGRA = [UInt8](repeating: 0, count: newW * newH * 4)
            self.scratchRGB = [UInt8](repeating: 0, count: newW * newH * 3)
            var rescaledOk = false
            var usedAse = false
            var histOk = false
            if let pb = self.lastPB {
                let r = self.convertPixelBuffer(pb, dstW: newW, dstH: newH,
                                                outRGB: &self.scratchRGB, outBGRA: &self.scratchBGRA, outHist: &self.scratchHist)
                usedAse = r.usedAse; histOk = r.hasHist; rescaledOk = true
            }
            self.cond.lock()
            if rescaledOk {
                self.latestRGB = self.scratchRGB
                self.prevRGB = self.scratchRGB
                self.latestPB = self.lastPB
                self.latestHist = self.scratchHist
                self.prevHist = self.scratchHist
                self.hasHwHist = histOk
                self.frameTimeMs = Clock.ms()
                if self.frameSeq == 0 { self.frameSeq = 1 }
            } else {
                self.latestRGB = [UInt8](repeating: 0, count: newW * newH * 3)
                self.prevRGB = [UInt8](repeating: 0, count: newW * newH * 3)
                self.frameSeq = 0
            }
            self.cond.broadcast()
            self.cond.unlock()
            self.metaLock.lock(); self._hwAseActive = usedAse; self.metaLock.unlock()
        }
    }

    private func clampedSourceRect(for globalRect: CGRect) -> CGRect {
        let localX = max(0.0, min(displaySize.width - 64.0, globalRect.minX - displayOrigin.x))
        let localY = max(0.0, min(displaySize.height - 64.0, globalRect.minY - displayOrigin.y))
        let localW = max(64.0, min(displaySize.width - localX, globalRect.width))
        let localH = max(64.0, min(displaySize.height - localY, globalRect.height))
        return CGRect(x: localX, y: localY, width: localW, height: localH)
    }

    func updateWindowBoundsIfChanged(_ newRect: CGRect) -> Bool {
        let old = area
        area = newRect
        guard isWindowCapture, let st = stream, let cfg = streamCfg else { return false }
        let moved = abs(newRect.minX - old.minX) >= 6 || abs(newRect.minY - old.minY) >= 6
        let resized = abs(newRect.width - old.width) >= 12 || abs(newRect.height - old.height) >= 12
        if !resized && !(pidInclusiveCapture && moved) { return false }
        let maxDim = 1280.0
        let scale = min(1.0, maxDim / max(newRect.width, newRect.height))
        let srcW = max(64, (Int((newRect.width * scale).rounded()) / 2) * 2)
        let srcH = max(64, (Int((newRect.height * scale).rounded()) / 2) * 2)
        cfg.width = srcW
        cfg.height = srcH
        if pidInclusiveCapture {
            cfg.sourceRect = clampedSourceRect(for: newRect)
        }
        let sem = DispatchSemaphore(value: 0)
        st.updateConfiguration(cfg) { _ in sem.signal() }
        _ = sem.wait(timeout: .now() + 0.5)
        return true
    }

    func start(windowQuery: String?, windowID: CGWindowID?, displayIndex: Int?) async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        let filter: SCContentFilter
        var resolvedWin: SCWindow? = nil
        if let wid = windowID {
            guard let win = content.windows.first(where: { $0.windowID == wid }) else {
                throw NSError(domain: "FlashCUA", code: 1, userInfo: [NSLocalizedDescriptionKey: "Window ID \(wid) not found"])
            }
            resolvedWin = win
        } else if let query = windowQuery?.lowercased(), !query.isEmpty {
            let matches = content.windows.filter { win in
                let appName = (win.owningApplication?.applicationName ?? "").lowercased()
                let title = (win.title ?? "").lowercased()
                return win.frame.width >= 100 && win.frame.height >= 100 &&
                       (title.contains(query) || appName.contains(query))
            }
            guard let win = matches.first else {
                throw NSError(domain: "FlashCUA", code: 2, userInfo: [NSLocalizedDescriptionKey: "No visible window matching '\(windowQuery!)' (use --list to inspect)"])
            }
            resolvedWin = win
        }

        if let win = resolvedWin {
            isWindowCapture = true
            area = win.frame
            targetPid = win.owningApplication?.processID
            targetWindowID = win.windowID

            // PID-Inclusive Display Capture: captures target app's window PLUS any right-click menus,
            // dropdown popovers, and modal Open/Save sheets belonging to owningApp while excluding all
            // other apps and our Fairy Orb overlay!
            let centerPt = CGPoint(x: win.frame.midX, y: win.frame.midY)
            if let owningApp = win.owningApplication,
               let disp = content.displays.first(where: { $0.frame.contains(centerPt) }) ?? content.displays.first {
                pidInclusiveCapture = true
                displayOrigin = disp.frame.origin
                displaySize = disp.frame.size
                targetLabel = "Window[\(win.windowID)] \(owningApp.applicationName) — \"\(win.title ?? "")\" (\(Int(area.width))x\(Int(area.height)) at \(Int(area.minX)),\(Int(area.minY))) [PID-inclusive]"
                filter = SCContentFilter(display: disp, including: [owningApp], exceptingWindows: [])
            } else {
                pidInclusiveCapture = false
                targetLabel = "Window[\(win.windowID)] \(win.owningApplication?.applicationName ?? "?") — \"\(win.title ?? "")\" (\(Int(area.width))x\(Int(area.height)) at \(Int(area.minX)),\(Int(area.minY)))"
                filter = SCContentFilter(desktopIndependentWindow: win)
            }
        } else {
            let displays = content.displays
            guard !displays.isEmpty else {
                throw NSError(domain: "FlashCUA", code: 3, userInfo: [NSLocalizedDescriptionKey: "No capturable displays found"])
            }
            isWindowCapture = false
            pidInclusiveCapture = false
            // Default to Monitor #2 (index 1) when present unless --display is explicitly specified!
            let idx: Int
            if let di = displayIndex, di >= 0 && di < displays.count {
                idx = di
            } else {
                idx = displays.count > 1 ? 1 : 0
            }
            let disp = displays[idx]
            area = disp.frame
            targetLabel = "Display[\(idx)] id=\(disp.displayID) (\(Int(area.width))x\(Int(area.height)) at \(Int(area.minX)),\(Int(area.minY)))"
            filter = SCContentFilter(display: disp, excludingWindows: [])
        }

        // Preserve exact source aspect ratio in SCStream so macOS emits ZERO black letterbox bars!
        let curArea = area
        let maxDim = 1280.0
        let scale = min(1.0, maxDim / max(curArea.width, curArea.height))
        let srcW = max(64, (Int((curArea.width * scale).rounded()) / 2) * 2)
        let srcH = max(64, (Int((curArea.height * scale).rounded()) / 2) * 2)

        let cfg = SCStreamConfiguration()
        cfg.width = srcW
        cfg.height = srcH
        if pidInclusiveCapture {
            cfg.sourceRect = clampedSourceRect(for: curArea)
        }
        cfg.scalesToFit = true
        if hdrCapture {
            // Probe 57 HDR/EDR capture: 64RGBAHalf extendedLinearDisplayP3 -> 0%-GPU IosaColorManagerMSR16 HDR->SDR!
            cfg.pixelFormat = kCVPixelFormatType_64RGBAHalf
            cfg.colorSpaceName = CGColorSpace.extendedLinearDisplayP3
        } else {
            cfg.pixelFormat = kCVPixelFormatType_32BGRA
            cfg.colorSpaceName = CGColorSpace.sRGB
        }
        cfg.minimumFrameInterval = CMTime(value: 1, timescale: 60)
        cfg.queueDepth = 3
        // Disable OS cursor compositing in --window mode so cursor flicker never invalidates Sparse-RLT/row-ckpts/histogram!
        cfg.showsCursor = !isWindowCapture
        cfg.ignoreShadowsSingleWindow = true
        cfg.capturesAudio = false
        streamCfg = cfg

        let st = SCStream(filter: filter, configuration: cfg, delegate: self)
        try st.addStreamOutput(self, type: .screen, sampleHandlerQueue: q)
        stream = st
        try await st.startCapture()
    }

    func stopSync() {
        if let st = stream {
            let sem = DispatchSemaphore(value: 0)
            st.stopCapture { _ in sem.signal() }
            _ = sem.wait(timeout: .now() + 1.0)
            stream = nil
        }
        q.sync {
            self.lastPB = nil
            self.cond.lock()
            self.latestPB = nil
            self.cond.unlock()
            if let ctx = self.msrCtx {
                fcua_msr_destroy(ctx)
                self.msrCtx = nil
            }
        }
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .screen,
              let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [[SCStreamFrameInfo: Any]],
              let status = attachments.first?[.status] as? Int,
              status == SCFrameStatus.complete.rawValue,
              let pb = sampleBuffer.imageBuffer else { return }

        let ts = Clock.ms()
        lastPB = pb
        let r = convertPixelBuffer(pb, dstW: w, dstH: h,
                                   outRGB: &scratchRGB, outBGRA: &scratchBGRA, outHist: &scratchHist)

        // Swap finished frame into shared state under cond.lock() in <10 us!
        cond.lock()
        swap(&latestRGB, &scratchRGB)
        latestPB = pb
        if r.hasHist {
            swap(&latestHist, &scratchHist)
        }
        hasHwHist = r.hasHist
        frameSeq += 1
        frameTimeMs = ts
        cond.broadcast()
        cond.unlock()
        metaLock.lock(); _hwAseActive = r.usedAse; metaLock.unlock()
    }

    // Snapshot fresh pre-action baseline right BEFORE hands.perform() so waitForRepaint diffs strictly
    // against pre-action pixels (NOT the stale pre-inference frame from 600-1200 ms ago!).
    func markPreActionBaseline() {
        cond.lock()
        if frameSeq > 0 {
            prevRGB = latestRGB
            if hasHwHist { prevHist = latestHist }
        }
        cond.unlock()
    }

    func grabFrame(after minTimeMs: Double, timeoutMs: Double = 600.0) -> (rgb: [UInt8], pb: CVPixelBuffer?, capMs: Double, seq: Int)? {
        let deadline = Date(timeIntervalSinceNow: timeoutMs / 1000.0)
        cond.lock()
        defer { cond.unlock() }
        while true {
            if frameSeq > 0 && frameTimeMs >= minTimeMs {
                let out = latestRGB
                prevRGB = out
                if hasHwHist { prevHist = latestHist }
                return (out, latestPB, max(0.0, frameTimeMs - minTimeMs), frameSeq)
            }
            if !cond.wait(until: deadline) { break }
        }
        if frameSeq > 0 {
            let out = latestRGB
            prevRGB = out
            if hasHwHist { prevHist = latestHist }
            return (out, latestPB, max(0.0, Clock.ms() - minTimeMs), frameSeq)
        }
        return nil
    }

    // Change-triggered adaptive settle wakeup: uses Apple Silicon IosaColorManager 3x128-bin
    // hardware ROI histogram L1 delta (0.1 us CPU, 0% GPU!) with automatic pixel-diff fallback.
    // When stabilize=true (Return/double!), waits for quiet window!
    func waitForRepaint(after actionDoneMs: Double, maxWaitMs: Double, stabilize: Bool = false, checkAbort: () -> Bool = { false }) -> (ms: Double, changed: Bool) {
        let t0 = Clock.ms()
        let firstBudget = stabilize ? max(maxWaitMs, 1100.0) : maxWaitMs
        let deadline = Date(timeIntervalSinceNow: firstBudget / 1000.0)
        cond.lock()
        var sawChange = false
        var lastChangeMs = t0
        var lastSnapshot = prevRGB
        var lastHistSnap = prevHist
        let quietMs = 240.0
        while true {
            if checkAbort() { break }
            if frameSeq > 0 && frameTimeMs >= actionDoneMs {
                var frameChanged = false
                if hasHwHist {
                    let l1 = latestHist.withUnsafeBufferPointer { a in
                        lastHistSnap.withUnsafeBufferPointer { b in
                            fcua_msr_hist_l1_diff(a.baseAddress, b.baseAddress)
                        }
                    }
                    // Hardware IosaColorManager L1 delta (>=24 filters 1px caret jitter while catching real button/glyph updates!)
                    if l1 >= 24 { frameChanged = true }
                } else if latestRGB.count == lastSnapshot.count {
                    var diffCount = 0
                    for i in stride(from: 0, to: latestRGB.count, by: 24) {
                        let d = Int(latestRGB[i]) - Int(lastSnapshot[i])
                        if d > 10 || d < -10 {
                            diffCount += 1
                            if diffCount >= 4 { frameChanged = true; break }
                        }
                    }
                }
                if frameChanged {
                    sawChange = true
                    lastChangeMs = Clock.ms()
                    lastSnapshot = latestRGB
                    if hasHwHist { lastHistSnap = latestHist }
                    if !stabilize { break }
                } else if stabilize && sawChange && (Clock.ms() - lastChangeMs) >= quietMs {
                    break
                }
            }
            let waitUntil = min(deadline, Date(timeIntervalSinceNow: 0.05))
            _ = cond.wait(until: waitUntil)
            if Date() >= deadline { break }
            if stabilize && sawChange && (Clock.ms() - lastChangeMs) >= quietMs { break }
        }
        cond.unlock()
        if sawChange && !stabilize && !checkAbort() {
            usleep(75_000) // Allow button-press release + state/display text update to finish painting
        }
        return (Clock.ms() - t0, sawChange)
    }
}

// MARK: - Binary IPC Bridge to Native C++ flashcua_engine --pipe

final class DesktopEngineClient {
    let proc = Process()
    let inPipe = Pipe()
    let outPipe = Pipe()
    private var buf = Data()

    init(enginePath: String, extraArgs: [String]) throws {
        proc.executableURL = URL(fileURLWithPath: enginePath)
        proc.arguments = ["--pipe", "--no-early-stop"] + extraArgs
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
        env["LLAMA_DFLASH2_TAU"] = env["LLAMA_DFLASH2_TAU"] ?? "0.08"
        env["LLAMA_DFLASH2_CONF_TEMP"] = env["LLAMA_DFLASH2_CONF_TEMP"] ?? "0.85"
        env["LLAMA_DFLASH2_ADAPTIVE"] = env["LLAMA_DFLASH2_ADAPTIVE"] ?? "0"
        env["LLAMA_DFLASH2_BYPASS"] = env["LLAMA_DFLASH2_BYPASS"] ?? "0"
        proc.environment = env
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.standardError
        try proc.run()

        guard let line = readLineWithTimeout(timeoutSec: 60.0, checkAbort: { false }), line.contains("\"ready\":true") else {
            stop()
            throw NSError(domain: "FlashCUA", code: 10, userInfo: [NSLocalizedDescriptionKey: "flashcua_engine failed to initialize (or timed out)"])
        }
    }

    private func readLineWithTimeout(timeoutSec: Double, checkAbort: () -> Bool) -> String? {
        let fd = outPipe.fileHandleForReading.fileDescriptor
        let deadline = Date(timeIntervalSinceNow: timeoutSec)
        var tmp = [UInt8](repeating: 0, count: 4096)
        while true {
            if let nl = buf.firstIndex(of: 0x0A) {
                let lineData = buf.prefix(upTo: nl)
                buf.removeSubrange(buf.startIndex...nl)
                return String(data: lineData, encoding: .utf8)
            }
            if checkAbort() { return nil }
            let remMs = Int32(max(1.0, min(100.0, deadline.timeIntervalSinceNow * 1000.0)))
            if deadline.timeIntervalSinceNow <= 0 {
                fputs("[flashcua_desktop] ERROR: engine IPC watchdog timeout (\(Int(timeoutSec))s)\n", stderr)
                return nil
            }
            var pfd = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let pr = poll(&pfd, 1, remMs)
            if pr < 0 {
                if errno == EINTR { continue }
                return nil
            }
            if pr == 0 { continue }
            if (pfd.revents & Int16(POLLIN)) != 0 {
                let n = Darwin.read(fd, &tmp, tmp.count)
                if n <= 0 { return nil }
                buf.append(contentsOf: tmp.prefix(n))
            } else if (pfd.revents & Int16(POLLHUP | POLLERR | POLLNVAL)) != 0 {
                return nil
            }
        }
    }

    func infer(w: Int, h: Int, rgb: [UInt8], postNote: String? = nil, resetCache: Bool = false, frameThink: Int? = nil, checkAbort: () -> Bool = { false }) -> [String: Any]? {
        let noteBytes = postNote.map { Data($0.utf8) } ?? Data()
        // flags bit 0 = reset temporal cache; bit 1 = fast post-image suffix note;
        // bit 2 = override per-frame think_budget using bits 16..23 (0 = reflex, >0 = bounded micro-CoT)!
        var flags: UInt32 = (resetCache ? 1 : 0) | 2
        if let ft = frameThink {
            let clamped = UInt32(min(255, max(0, ft)))
            flags |= 4 | (clamped << 16)
        }
        var hdr: [UInt32] = [0x46435541, UInt32(w), UInt32(h), flags, UInt32(noteBytes.count)]
        let fh = inPipe.fileHandleForWriting
        do {
            try fh.write(contentsOf: Data(bytes: &hdr, count: 20))
            if !noteBytes.isEmpty { try fh.write(contentsOf: noteBytes) }
            try rgb.withUnsafeBytes { raw in
                try fh.write(contentsOf: Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: raw.baseAddress!), count: raw.count, deallocator: .none))
            }
        } catch {
            fputs("[flashcua_desktop] ERROR: engine pipe write failed: \(error)\n", stderr)
            return nil
        }
        guard let line = readLineWithTimeout(timeoutSec: 30.0, checkAbort: checkAbort),
              let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return obj
    }

    func stop() {
        try? inPipe.fileHandleForWriting.close()
        if proc.isRunning {
            proc.terminate()
            proc.waitUntilExit()
        }
    }
}

// MARK: - CLI & Thread-Safe Global Abort Guard

enum AbortGuard {
    private static let lock = NSLock()
    nonisolated(unsafe) private static var aborted = false
    nonisolated(unsafe) static var requireModifierChord = false // In --background parallel mode, require Ctrl+Opt+ESC so user's plain ESC on Monitor #1 never aborts Nei-chan!
    static func trigger() {
        lock.lock(); aborted = true; lock.unlock()
    }
    static func pollEsc() -> Bool {
        lock.lock()
        let already = aborted
        lock.unlock()
        if already { return true }
        if CGEventSource.keyState(.combinedSessionState, key: 53) {
            if !requireModifierChord ||
               (CGEventSource.keyState(.combinedSessionState, key: 59) && CGEventSource.keyState(.combinedSessionState, key: 58)) {
                fputs("\n[flashcua_desktop] EMERGENCY STOP (\(requireModifierChord ? "Ctrl+Opt+ESC" : "ESC") detected)!\n", stderr)
                trigger()
                return true
            }
        }
        return false
    }
}

func computeAspectGrid(area: CGRect, targetTokens: Int) -> (Int, Int) {
    let aspect = max(0.35, min(3.0, Double(area.width) / max(1.0, Double(area.height))))
    let gw = max(6, min(28, Int((sqrt(Double(targetTokens) * aspect)).rounded())))
    let gh = max(6, min(24, Int((Double(targetTokens) / Double(gw)).rounded())))
    return (gw * 32, gh * 32)
}

@main
enum FlashCuaDesktopMain {
static func main() {
let cliArgs = Array(CommandLine.arguments.dropFirst())
func opt(_ name: String) -> String? {
    cliArgs.lastIndex(of: "--" + name).flatMap { $0 + 1 < cliArgs.count ? cliArgs[$0 + 1] : nil }
}
func hasFlag(_ name: String) -> Bool { cliArgs.contains("--" + name) }

if hasFlag("help") || hasFlag("h") {
    print("""
    Usage: flashcua_desktop --task "<goal>" [options]
           flashcua_desktop --list

    Target selection:
      --list                   List capturable macOS displays and windows, then exit
      --window <substring>     Capture & scope clicks to matching window (app name or title)
      --window-id <id>         Capture & scope clicks to exact CGWindowID
      --display <index>        Capture display N (default: Monitor #2 if present, else 0)

    Safety & execution:
      --dry-run                Capture + infer real RIL & coordinates, do NOT click or type
      --confirm                Ask [y/N/q] before executing each action
      --once                   Execute at most 1 step and exit
      --max-steps <N>          Maximum steps before stopping (default: 20)
      --step-delay-ms <N>      UI settle wait after each action in ms (default: 250)
      --keep-pointer           Snap cursor back to user position in --foreground mode
      --no-keep-pointer        Leave cursor where FlashCUA clicked in --foreground mode
      --background             Zero-interference background AX + window-stamped postToPid delivery (default ON for --window)
      --foreground             Legacy foreground HID tap mode (moves system cursor & activates target app)
      --post-to-pid            Alias for --background
      --cursor                 Show glowing Fairy Orb virtual second cursor + stardust trail (default ON; invisible to VLM!)
      --no-cursor              Hide the Fairy Orb virtual cursor overlay
      --sticky-zoom            Keep «zoom!X1,Y1,X2,Y2» active after clicks until «unzoom!» (default: auto-unzoom)
      --json                   Emit one JSON record per step on stdout

    Engine options:
      --size <WxH>             Explicit VLM input resolution (default: auto aspect-matched ~240 tokens)
      --adaptive-res           Start at fast ~112-token aspect-matched grid and auto-zoom to ~240 tokens on noop/retry
      --rlt <K>                Active-cell Sparse-RLT budget (default: auto ~20% of grid; 0 = dense)
      --no-ax                  Disable live AXUIElement hybrid control grounding (default: ON for --window)
      --ocr <mode>             Zero-GPU OCR fallback mode: auto (default), always, accurate (H15 ANE), off
      --no-ocr                 Disable zero-GPU OCR fallback completely
      --saliency <mode>        Probe 71 H15 ANE saliency zoom hint: auto (default), always, off (0% GPU)
      --no-saliency            Disable H15 ANE visual saliency hints
      --hdr                    Probe 57 0%-GPU HDR10/EDR -> SDR capture & IosaColorManagerMSR16 tone-mapping
      --transform <0..7>       Probe 107 0%-GPU MSR17 hardware flip/rotate bitmask (4=90CW, 3=180, 7=270CW)
      --rotate <deg>           Shorthand for --transform (0, 90, 180, or 270 degrees CW)
      --color-remap <0..4>     Probe 107 0%-GPU MSR17 CSC remap (1=invert, 2=luma gray, 3=mean gray, 4=inv gray)
      --pixel-avg              Probe 107 0%-GPU MSR17 hardware box/area downscaler (PixelAveraging=@YES)
      --no-msr                 Disable Apple Silicon MSR_ASE_CORE (0x09b) hardware scaler & ROI histogram
      --roi <X,Y,W,H>          Normalized 0..999 ROI for hardware IosaColorManager change histogram
      --no-row-ckpt            Disable GPU-resident top-row KV/GDN checkpoints
      --mmproj-ane             Run vision encoder on H15 ANE MIL (Patch 0096 GGML_ANE_ASYNC_PIPE)
      --max-tok <N>            Max tokens per RIL command (default: 64)
      --think <N>              Enable bounded micro-CoT budget (e.g. 64) on every step (default: 0 = reflex)
      --auto-think <N>         Reflex by default, auto-shift to bounded micro-CoT (N tok) on repeated/stuck steps
      --plan <s1|s2|...>       Pipe-delimited stateful checklist injected & tracked across steps
      --no-draft               Disable DFlash2 speculative decoding
      --drafter <path>         Custom DFlash2 drafter GGUF
      --mmproj <path>          Custom mmproj GGUF
      --model <path>           Custom target model GGUF
      --save-frames <dir>      Record step frames (0%-GPU HW JPEG by default!) + trajectory.jsonl
      --save-format <jpg|ppm>  Frame recording format for --save-frames (default: jpg via AppleJPEGHalV8)
    """)
    exit(0)
}

setvbuf(stdout, nil, _IOLBF, 0)

if hasFlag("list") {
    let sem = DispatchSemaphore(value: 0)
    Task {
        do {
            let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
            print("=== Displays (\(content.displays.count)) ===")
            for (i, d) in content.displays.enumerated() {
                print("  [\(i)] displayID=\(d.displayID) frame=(\(Int(d.frame.minX)),\(Int(d.frame.minY)) \(Int(d.frame.width))x\(Int(d.frame.height)))")
            }
            print("\n=== Visible Windows ===")
            for w in content.windows where w.frame.width >= 100 && w.frame.height >= 100 {
                let appName = w.owningApplication?.applicationName ?? "?"
                let title = w.title ?? ""
                if appName == "Window Server" || appName == "Wallpaper" { continue }
                print("  id=\(w.windowID) pid=\(w.owningApplication?.processID ?? 0) app=\"\(appName)\" title=\"\(title)\" frame=(\(Int(w.frame.minX)),\(Int(w.frame.minY)) \(Int(w.frame.width))x\(Int(w.frame.height)))")
            }
        } catch {
            fputs("SCShareableContent failed: \(error)\n", stderr)
            exit(1)
        }
        sem.signal()
    }
    sem.wait()
    exit(0)
}

guard let taskGoal = opt("task"), !taskGoal.isEmpty else {
    fputs("ERROR: --task \"<goal>\" is required (or use --list / --help)\n", stderr)
    exit(1)
}

let adaptiveRes = hasFlag("adaptive-res")
let explicitSize = opt("size")
let explicitRlt = opt("rlt")
let initialDims = explicitSize?.split(separator: "x").compactMap { Int($0) }
func roundTo32(_ d: Int) -> Int { max(64, min(2048, ((d + 16) / 32) * 32)) }
var capW = (initialDims?.count == 2) ? roundTo32(initialDims![0]) : (adaptiveRes ? 448 : 640)
var capH = (initialDims?.count == 2) ? roundTo32(initialDims![1]) : (adaptiveRes ? 256 : 384)
let windowQuery = opt("window")
let windowIDStr = opt("window-id")
let windowID: UInt32? = {
    guard let s = windowIDStr else { return nil }
    guard let v = UInt32(s) else {
        fputs("ERROR: invalid --window-id '\(s)' (must be a positive integer CGWindowID)\n", stderr)
        exit(1)
    }
    return v
}()
let displayIndex = opt("display").flatMap { Int($0) }
let dryRun = hasFlag("dry-run")
let confirmEach = hasFlag("confirm")
let runOnce = hasFlag("once")
let jsonMode = hasFlag("json")
let maxSteps = runOnce ? 1 : max(1, Int(opt("max-steps") ?? "20") ?? 20)
let stepDelayMs = Int(opt("step-delay-ms") ?? "250") ?? 250
let fixedDelay = hasFlag("fixed-delay")
let isWindowTarget = (windowQuery != nil || windowID != nil)
// Zero-interference background delivery is DEFAULT ON for --window/--window-id so senpai's real mouse & keyboard stay 100% free!
let backgroundMode = hasFlag("foreground") ? false : (hasFlag("background") || hasFlag("post-to-pid") || isWindowTarget)
let showCursor = !hasFlag("no-cursor")
let stickyZoom = hasFlag("sticky-zoom")
let keepPointer = hasFlag("no-keep-pointer") ? false : (hasFlag("keep-pointer") || (!backgroundMode && isWindowTarget))
let saveFramesDir = opt("save-frames")
let saveFormat = (opt("save-format") ?? "jpg").lowercased()

let useAxGround = !hasFlag("no-ax") && (windowQuery != nil || windowID != nil)
let ocrMode: OcrMode = hasFlag("no-ocr") ? .off : OcrMode.parse(opt("ocr"))
let saliencyMode: String = hasFlag("no-saliency") ? "off" : (opt("saliency") ?? "auto").lowercased()
let hdrMode = hasFlag("hdr")
let transformMode: Int = {
    if let raw = opt("transform"), let v = Int(raw), v >= 0 && v <= 7 { return v }
    if let deg = opt("rotate").flatMap({ Int($0) }) {
        switch deg {
        case 90:  return 4
        case 180: return 3
        case 270: return 7
        default:  return 0
        }
    }
    return 0
}()
let colorRemapMode: Int = {
    if let raw = opt("color-remap"), let v = Int(raw), v >= 0 && v <= 4 { return v }
    return 0
}()
let pixelAvgMode = hasFlag("pixel-avg")
let useHwMsr = !hasFlag("no-msr")
let roiSpec: (x: Int, y: Int, w: Int, h: Int)? = opt("roi").flatMap { s in
    let p = s.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    return p.count == 4 ? (p[0], p[1], p[2], p[3]) : nil
}
let defaultEnginePath = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appendingPathComponent("flashcua_engine").path
let enginePath = opt("engine") ?? defaultEnginePath
let rltBudget = explicitRlt ?? (adaptiveRes ? "32" : "48")
let maxTok = opt("max-tok") ?? "96"
let thinkBudget = opt("think") ?? "0"
let baseThinkInt = Int(thinkBudget) ?? 0
let autoThinkBudget = Int(opt("auto-think") ?? "0") ?? 0
let planSteps: [String] = (opt("plan") ?? "")
    .split(separator: "|")
    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
    .filter { !$0.isEmpty }
let noDraft = hasFlag("no-draft")
let useMmprojAne = hasFlag("mmproj-ane")
let drafterPath = opt("drafter") ?? ProcessInfo.processInfo.environment["FLASHCUA_DRAFTER"]
let mmprojPath = opt("mmproj") ?? ProcessInfo.processInfo.environment["FLASHCUA_MMPROJ"] ?? "/Volumes/External NVMe/Models/mmproj-Qwen4-35B-A3B-F16.gguf"
let modelPath = opt("model") ?? ProcessInfo.processInfo.environment["FLASHCUA_MODEL"]

let thinkNote = (baseThinkInt > 0 || autoThinkBudget > 0) ? "\nWhen <think> is open, keep it to 1 brief sentence checking current State vs Done, then close </think> and output «...»." : ""
let desktopSysPrompt = """
macOS desktop agent. Output ONLY RIL inside « » per screenshot. No prose.
Coords X,Y in 0..999 (0,0 top-left, 999,999 bottom-right).
Commands: «click!X,Y» «double!X,Y» «right!X,Y» «middle!X,Y» «move!X,Y» «drag!X1,Y1,X2,Y2» «scroll!N,X,Y» (N<0 down, N>0 up) «type!"text"» «key!cmd,a» «zoom!X1,Y1,X2,Y2» «unzoom!» «noop!» «done!"summary"» «fail!"reason"»
Chain deterministic same-screen actions with > for speed (up to 6 per turn), e.g. «click!X,Y>type!"text">key!Return», «click!X,Y>type!"text">key!cmd,a>key!cmd,b», or «click!X1,Y1>click!X2,Y2>click!X3,Y3».
Stop a chain before actions needing visual feedback (folder open, Return output, scroll) and NEVER chain «done!"summary"» with earlier actions — verify the result on screen first, then call «done!"summary"» alone (always include the requested result/value inside quotes!).
Use «zoom!X1,Y1,X2,Y2» for tiny/unclear text or icons (hardware 2x-4x crisp upscale).
When UI["label"@(X,Y)] coordinates are listed, use those exact X,Y centers for matching controls.
Act only on visible elements. NEVER call «done!"summary"» until EVERY step of the task is visibly complete on screen.\(thinkNote)
"""

signal(SIGPIPE, SIG_IGN)
let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical], reason: "FlashCUA-Apple9 Desktop CUA")
_ = activity

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
MainActor.assumeIsolated { DesktopHands.readLayout() }

let debugAx = hasFlag("debug-ax")
AbortGuard.requireModifierChord = backgroundMode

// Global + Local + HID-polled emergency stop (Ctrl+Opt+ESC in parallel --background mode; plain ESC in --foreground!)
func isKillEvent(_ ev: NSEvent) -> Bool {
    guard ev.keyCode == 53,
          ev.cgEvent?.getIntegerValueField(.eventSourceUserData) != DesktopHands.mark else { return false }
    if AbortGuard.requireModifierChord {
        return ev.modifierFlags.contains([.control, .option])
    }
    return true
}
NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { ev in
    if isKillEvent(ev) {
        fputs("\n[flashcua_desktop] EMERGENCY STOP (\(AbortGuard.requireModifierChord ? "Ctrl+Opt+ESC" : "ESC") pressed)!\n", stderr)
        AbortGuard.trigger()
    }
}
NSEvent.addLocalMonitorForEvents(matching: .keyDown) { ev in
    if isKillEvent(ev) {
        fputs("\n[flashcua_desktop] EMERGENCY STOP (\(AbortGuard.requireModifierChord ? "Ctrl+Opt+ESC" : "ESC") pressed)!\n", stderr)
        AbortGuard.trigger()
    }
    return ev
}

if !dryRun && !AXIsProcessTrusted() {
    fputs("[flashcua_desktop] WARN: AXIsProcessTrusted() == false; global CGEvent injection may be blocked unless Accessibility is enabled.\n", stderr)
}

let useRowCkpt = !hasFlag("no-row-ckpt")
var engineArgs = [
    "--prefix", "«",
    "--mmproj", mmprojPath,
    "--sys", desktopSysPrompt,
    "--task", "Task: \(taskGoal)\n",
    "--max-tok", maxTok,
    "--think", thinkBudget,
    "--max-xd", "3",
    "--rlt", rltBudget,
]
if useRowCkpt { engineArgs.append("--row-ckpt") }
if useMmprojAne { engineArgs.append("--mmproj-ane") }
if noDraft { engineArgs.append("--no-draft") }
if let drafterPath { engineArgs += ["--drafter", drafterPath] }
if let modelPath { engineArgs += ["--model", modelPath] }

let eyes = DesktopEyes(w: capW, h: capH, enableMsr: useHwMsr, hdrCapture: hdrMode,
                       transformMode: transformMode, colorRemap: colorRemapMode, pixelAveraging: pixelAvgMode)
eyes.roiNorm = roiSpec
let client: DesktopEngineClient
do {
    client = try DesktopEngineClient(enginePath: enginePath, extraArgs: engineArgs)
} catch {
    fputs("[flashcua_desktop] Engine start failed: \(error)\n", stderr)
    exit(1)
}

Thread.detachNewThread {
    Thread.current.qualityOfService = .userInteractive
    let startSem = DispatchSemaphore(value: 0)
    var capErr: Error?
    Task {
        do { try await eyes.start(windowQuery: windowQuery, windowID: windowID, displayIndex: displayIndex) }
        catch { capErr = error }
        startSem.signal()
    }
    startSem.wait()
    if let capErr {
        fputs("[flashcua_desktop] ScreenCaptureKit start failed: \(capErr)\n", stderr)
        client.stop()
        exit(1)
    }

    // Auto aspect-preserving VLM grid when --size was not explicitly fixed (prevents portrait/narrow
    // windows like Calculator from being stretched horizontally into 640x384!).
    if explicitSize == nil {
        let targetTok = adaptiveRes ? 112 : 240
        let (autoW, autoH) = computeAspectGrid(area: eyes.area, targetTokens: targetTok)
        if autoW != capW || autoH != capH {
            capW = autoW; capH = autoH
            eyes.setOutputSize(w: capW, h: capH)
        }
    }

    let hands = DesktopHands(
        area: { eyes.area },
        activeRect: { eyes.activeCaptureCGRect() },
        targetPid: eyes.targetPid,
        targetWindowID: { eyes.targetWindowID },
        backgroundMode: backgroundMode,
        dry: dryRun,
        keepPointer: keepPointer,
        showCursor: showCursor,
        checkAbort: AbortGuard.pollEsc
    )

    if showCursor {
        FairyCursorOverlay.shared.start(forCGRect: eyes.area)
    }

    // Clean SIGINT/SIGTERM teardown so held modifiers / mouse buttons / overlay are NEVER left behind!
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let sigQueue = DispatchQueue(label: "flashcua.signals")
    let sigSources: [DispatchSourceSignal] = [SIGINT, SIGTERM].map { sig in
        let src = DispatchSource.makeSignalSource(signal: sig, queue: sigQueue)
        src.setEventHandler {
            fputs("\n[flashcua_desktop] Signal \(sig) received — releasing modifiers & shutting down cleanly...\n", stderr)
            AbortGuard.trigger()
            hands.letGo()
            if showCursor { FairyCursorOverlay.shared.stop() }
            eyes.stopSync()
            client.stop()
            exit(130)
        }
        src.resume()
        return src
    }
    _ = sigSources

    // Only activate target app in explicit --foreground mode (NEVER steal focus in zero-interference --background mode!)
    if !dryRun && !hands.backgroundMode, let pid = eyes.targetPid {
        DispatchQueue.main.sync {
            _ = NSRunningApplication(processIdentifier: pid)?.activate(options: [])
        }
        usleep(120_000)
    }

    if !jsonMode {
        print("FlashCUA-Apple9 Live Desktop CUA")
        print("  Target  : \(eyes.targetLabel)")
        print("  Input   : \(capW)x\(capH) | RLT=\(rltBudget) | AX=\(useAxGround ? "ON" : "OFF") | OCR=\(ocrMode.rawValue.uppercased()) | SAL=\(saliencyMode.uppercased()) | HDR=\(hdrMode ? "MSR16" : "SDR") | MSR_HW=\(eyes.hwMsrActive ? "ON" : "OFF") | Mode=\(hands.backgroundMode ? "BG-VIRTUAL" : "FG-HID") | Orb=\(showCursor ? "ON" : "OFF") | max_steps=\(maxSteps) | dry_run=\(dryRun)")
        print("  Task    : \(taskGoal)")
        print("  Safety  : Press \(AbortGuard.requireModifierChord ? "Ctrl+Opt+ESC" : "ESC") anytime for immediate emergency stop")
    }

    if let saveFramesDir {
        try? FileManager.default.createDirectory(atPath: saveFramesDir, withIntermediateDirectories: true)
    }

    let ocrGrounder = LiveOCRGrounder()
    let mediaCtx: OpaquePointer? = (saliencyMode != "off" || saveFramesDir != nil) ? fcua_media_create() : nil
    defer { if let mc = mediaCtx { fcua_media_destroy(mc) } }
    var history: [String] = []
    var totalMsSum = 0.0
    var waitMsSum = 0.0
    var stepsRun = 0
    var finalStatus = "max_steps"
    var finalMessage = ""
    var escalatedHiRes = false
    var lastRilNoChange = ""
    var repeatNoChangeCount = 0
    var lastRawRil = ""
    var repeatRawCount = 0
    var planCursor = 0
    var prevShortState = ""
    var prevStateLine = ""
    var lastActionDoneMs = 0.0
    var needCacheReset = false

    usleep(120_000) // Let SCStream deliver initial clean frame

    for stepIdx in 1...maxSteps {
        if AbortGuard.pollEsc() {
            hands.letGo()
            finalStatus = "aborted"
            break
        }

        // Pass lastActionDoneMs so already-settled static frames return in <0.1 ms instead of stalling 600 ms!
        guard let frame = eyes.grabFrame(after: stepIdx == 1 ? 0.0 : lastActionDoneMs) else {
            fputs("[flashcua_desktop] ERROR: ScreenCaptureKit frame timeout\n", stderr)
            finalStatus = "capture_timeout"
            break
        }

        var savedFrameRel = ""
        if let saveFramesDir {
            let baseName = "step_\(String(format: "%02d", stepIdx))"
            var savedHwJpg = false
            if saveFormat != "ppm", let mc = mediaCtx, let pb = frame.pb {
                let jpgName = "\(baseName).jpg"
                let jpgPath = "\(saveFramesDir)/\(jpgName)"
                var jpgBytes: Int = 0
                var usedHw = false
                if fcua_hw_jpeg_save_pb(mc, pb, jpgPath, 0.85, &jpgBytes, &usedHw) == 0 {
                    savedHwJpg = true
                    savedFrameRel = jpgName
                }
            }
            if !savedHwJpg {
                let ppmName = "\(baseName).ppm"
                let ppmPath = "\(saveFramesDir)/\(ppmName)"
                var ppmData = Data("P6\n\(capW) \(capH)\n255\n".utf8)
                ppmData.append(contentsOf: frame.rgb)
                try? ppmData.write(to: URL(fileURLWithPath: ppmPath))
                savedFrameRel = ppmName
            }
        }

        // Ultra-terse post-image action history + task-filtered live AXUIElement control map (<80 tok, 0 ms Chunk-0 re-prefill!)
        // Place UI[...] -> Plan (if any) -> Steps (with observed state transitions!) -> State right before Next:!
        var axSnap = LiveAXGrounder.SnapshotResult(stateLine: "", shortState: "", uiLine: "", liveFrame: nil, coordsToLabel: [], hasTaskMatch: false)
        let activeZoomCG: CGRect? = eyes.zoomNormRect != nil ? eyes.activeCaptureCGRect() : nil
        if useAxGround, let pid = eyes.targetPid {
            axSnap = LiveAXGrounder.snapshot(pid: pid, area: eyes.area, zoomRect: activeZoomCG, taskHint: taskGoal, checkAbort: AbortGuard.pollEsc)
            if let lf = axSnap.liveFrame {
                if eyes.updateWindowBoundsIfChanged(lf) { needCacheReset = true }
            }
            if debugAx && !jsonMode {
                print("           [AX] \(axSnap.stateLine) | \(axSnap.uiLine)")
            }
        }
        // Probe 69 Zero-GPU OCR fallback: triggers automatically on sparse-AX / canvas / Electron / --display /
        // foveated zoom / stalled steps (0 AGXG15S GPU calls, 0 H11ANEIn ANE calls in fast mode!)
        let shouldRunOcr: Bool = {
            switch ocrMode {
            case .off: return false
            case .always, .accurate: return true
            case .auto:
                return !useAxGround
                    || axSnap.coordsToLabel.count < 4
                    || (!axSnap.hasTaskMatch && axSnap.coordsToLabel.count < 10)
                    || eyes.zoomNormRect != nil
                    || repeatNoChangeCount >= 1
                    || repeatRawCount >= 1
            }
        }()
        if shouldRunOcr, let pb = frame.pb {
            let ocrRes = ocrGrounder.scan(
                pixelBuffer: pb,
                frameSeq: frame.seq,
                zoomNormRect: eyes.zoomNormRect,
                accurate: ocrMode == .accurate,
                autoEscalateOnEmpty: eyes.zoomNormRect != nil
            )
            let fused = LiveOCRGrounder.fuse(ax: axSnap, ocr: ocrRes, taskHint: taskGoal)
            axSnap = fused.snapshot
            if debugAx && !jsonMode {
                let tag = ocrRes.usedAccurate ? "ANE-ACC" : "CPU-FAST"
                let cacheTag = ocrRes.fromCache ? " cached" : ""
                print(String(format: "           [OCR:%@%@] +%d fused (%d raw, %.1f ms) | %@", tag, cacheTag, fused.addedCount, ocrRes.items.count, ocrRes.elapsedMs, axSnap.uiLine))
            }
        }
        // Annotate previous step in history with its newly observed shortState transition (AX or OCR!)
        if !history.isEmpty && !axSnap.shortState.isEmpty && axSnap.shortState != prevShortState {
            history[history.count - 1] += "[->\(axSnap.shortState)]"
        }
        if !axSnap.shortState.isEmpty { prevShortState = axSnap.shortState }
        if !axSnap.stateLine.isEmpty { prevStateLine = axSnap.stateLine }
        // Probe 71 H15 ANE Visual Saliency (VCPImageSaliencyAnalyzer, 0% GPU, ~1.5-5 ms):
        // Triggers on stalled steps or empty AX+OCR frames (or --saliency always) to suggest foveated «zoom!...» ROIs!
        var saliencyHint = ""
        let shouldRunSal = (saliencyMode == "always") ||
            (saliencyMode == "auto" && (repeatNoChangeCount >= 1 || repeatRawCount >= 1 || axSnap.coordsToLabel.isEmpty))
        if shouldRunSal, let mc = mediaCtx, let pb = frame.pb {
            var boxes = [fcua_sal_box](repeating: fcua_sal_box(x1: 0, y1: 0, x2: 0, y2: 0, confidence: 0), count: 3)
            var salCount: Int32 = 0
            var salMs: Double = 0.0
            let src = boxes.withUnsafeMutableBufferPointer { buf in
                fcua_ane_saliency_boxes(mc, pb, buf.baseAddress, Int32(buf.count), &salCount, &salMs)
            }
            if src == 0 && salCount > 0 {
                let parts = boxes.prefix(Int(salCount)).map { "(\($0.x1),\($0.y1))-(\($0.x2),\($0.y2))" }
                saliencyHint = "Focus[\(parts.joined(separator: " "))]"
                if debugAx && !jsonMode {
                    print(String(format: "           [SAL:H15-ANE] %d box(es) in %.2f ms | %@", salCount, salMs, saliencyHint))
                }
            }
        }
        var postNote = ""
        if let z = eyes.zoomNormRect {
            postNote += "\nZoom: active on (\(Int(z.minX)),\(Int(z.minY)))-(\(Int(z.maxX)),\(Int(z.maxY))) via MSR_ASE_CORE; coords 0..999 map inside zoomed view (call «unzoom!» to return)."
        }
        if !axSnap.uiLine.isEmpty { postNote += "\n\(axSnap.uiLine)" }
        if !saliencyHint.isEmpty { postNote += "\n\(saliencyHint)" }
        if !planSteps.isEmpty {
            let clampedIdx = min(planCursor, planSteps.count - 1)
            let doneStr = planCursor > 0 ? "Completed \(planCursor)/\(planSteps.count). " : ""
            postNote += "\nPlan hint: \(doneStr)Target step (\(clampedIdx + 1)/\(planSteps.count)): \(planSteps[clampedIdx]) (verify visually against State before advancing)."
        }
        if !history.isEmpty {
            let numbered = history.suffix(8).enumerated().map { (i, item) in
                let num = max(1, history.count - min(8, history.count) + i + 1)
                return "\(num).\(item)"
            }.joined(separator: " ")
            postNote += "\nSteps: \(numbered)"
            if repeatNoChangeCount >= 2 || repeatRawCount >= 2 {
                postNote += "\nNote: previous action repeated/unchanged; check State and advance to the next step or adjust coords."
            }
        }
        if !axSnap.stateLine.isEmpty { postNote += "\n\(axSnap.stateLine)" }
        postNote += "\nNext:"

        // Two-Gear dynamic think selection: reflex (0) by default, auto-escalate to autoThinkBudget if stuck/repeating!
        let stepThink: Int? = {
            if baseThinkInt > 0 { return baseThinkInt }
            if autoThinkBudget > 0 && (repeatNoChangeCount >= 2 || repeatRawCount >= 2) {
                return autoThinkBudget
            }
            return autoThinkBudget > 0 ? 0 : nil
        }()

        let doReset = needCacheReset
        needCacheReset = false
        guard let res = client.infer(w: capW, h: capH, rgb: frame.rgb, postNote: postNote, resetCache: doReset, frameThink: stepThink, checkAbort: AbortGuard.pollEsc),
              let ril = res["ril"] as? String else {
            if AbortGuard.pollEsc() {
                hands.letGo()
                finalStatus = "aborted"
            } else {
                fputs("[flashcua_desktop] ERROR: inference failed\n", stderr)
                finalStatus = "infer_error"
            }
            break
        }

        // CRITICAL safety check: if ESC was pressed during inference, abort BEFORE executing anything!
        if AbortGuard.pollEsc() {
            hands.letGo()
            finalStatus = "aborted"
            break
        }

        let vitMs = res["vit_ms"] as? Double ?? 0
        let preMs = res["pre_ms"] as? Double ?? 0
        let decMs = res["dec_ms"] as? Double ?? 0
        let totMs = res["tot_ms"] as? Double ?? 0
        let imgTok = res["img_tok"] as? Int ?? 0
        let ckptRows = res["rows"] as? Int ?? 0
        totalMsSum += totMs
        stepsRun += 1

        var reader = RilReader()
        let parsed = reader.feed(ril[...])
        let errMsg = parsed.compactMap { DesktopHands.problem($0) }.first
        let desc = parsed.isEmpty ? "UNPARSED" : parsed.map { hands.describe($0) }.joined(separator: " > ")

        if let saveFramesDir {
            let trajPath = "\(saveFramesDir)/trajectory.jsonl"
            let trajRec: [String: Any] = [
                "step": stepIdx,
                "frame": savedFrameRel,
                "size": "\(capW)x\(capH)",
                "task": taskGoal,
                "ril": ril,
                "action": desc,
                "error": errMsg ?? "",
                "ax_state": axSnap.stateLine,
                "ui": axSnap.uiLine,
                "tot_ms": totMs,
                "vit_ms": vitMs,
                "pre_ms": preMs,
                "dec_ms": decMs
            ]
            if let jd = try? JSONSerialization.data(withJSONObject: trajRec),
               var lineData = Optional(jd) {
                lineData.append(0x0A)
                if FileManager.default.fileExists(atPath: trajPath),
                   let fh = FileHandle(forWritingAtPath: trajPath) {
                    fh.seekToEndOfFile()
                    fh.write(lineData)
                    try? fh.close()
                } else {
                    try? lineData.write(to: URL(fileURLWithPath: trajPath))
                }
            }
        }

        if jsonMode {
            let rec: [String: Any] = [
                "step": stepIdx,
                "ril": ril,
                "action": desc,
                "error": errMsg ?? "",
                "dry_run": dryRun,
                "size": "\(capW)x\(capH)",
                "img_tok": imgTok,
                "rows": ckptRows,
                "vit_ms": vitMs,
                "pre_ms": preMs,
                "dec_ms": decMs,
                "tot_ms": totMs
            ]
            if let jd = try? JSONSerialization.data(withJSONObject: rec), let js = String(data: jd, encoding: .utf8) {
                print(js)
            }
        } else {
            let modeTag = dryRun ? "DRY " : "EXEC"
            print(String(format: "  [%02d/%02d] %@ | %5.1f ms (vit=%4.1f[%3dt] pre=%5.1f[r%02d] dec=%5.1f) | %-24@ | %@",
                         stepIdx, maxSteps, modeTag, totMs, vitMs, imgTok, preMs, ckptRows, decMs, ril, desc))
        }

        if let errMsg {
            if !jsonMode { print("           [!] RIL validation error: \(errMsg)") }
            history.append("\(ril)[ERR:\(errMsg)]")
            if adaptiveRes && !escalatedHiRes {
                let (hiW, hiH) = computeAspectGrid(area: eyes.area, targetTokens: 240)
                capW = hiW; capH = hiH; eyes.setOutputSize(w: capW, h: capH); escalatedHiRes = true; needCacheReset = true
                if !jsonMode { print("           [↑] Adaptive zoom -> \(capW)x\(capH)") }
            }
            continue
        }

        if parsed.isEmpty {
            history.append("\(ril)[ERR:unparsed]")
            continue
        }

        if confirmEach && !dryRun {
            fputs("  Execute \(desc)? [y/N/q]: ", stderr)
            let ans = (readLine() ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if ans == "q" { finalStatus = "aborted"; break }
            if ans != "y" {
                history.append("\(ril)[SKIP]")
                continue
            }
        }

        // Handle terminal / foveated zoom / noop-zoom / multi-step > chains sequentially!
        var hitTerminal = false
        var didAdaptiveZoom = false
        var executedAny = false
        var needsStabilize = false
        var allPassive = true
        var lastPointVerb: (name: String, pt: CGPoint)? = nil

        if !dryRun {
            // Snapshot fresh pre-action visual baseline right BEFORE execution!
            eyes.markPreActionBaseline()
        }

        for step in parsed.prefix(8) {
            if AbortGuard.pollEsc() {
                hands.letGo()
                finalStatus = "aborted"
                hitTerminal = true
                break
            }
            if case .event(let name, let args, _) = step {
                if name == "done" {
                    // Never allow unverified chained «action>...>done!» — require seeing the post-action frame first!
                    if executedAny { break }
                    hands.letGo()
                    finalStatus = "done"
                    finalMessage = args.first ?? ""
                    hitTerminal = true
                    break
                }
                if name == "fail" {
                    hands.letGo()
                    finalStatus = "fail"
                    finalMessage = args.first ?? ""
                    hitTerminal = true
                    break
                }
                if name == "zoom", args.count == 4,
                   let x1 = Double(args[0]), let y1 = Double(args[1]),
                   let x2 = Double(args[2]), let y2 = Double(args[3]) {
                    // Compose nested zooms cleanly against current normalized zoom box
                    let baseZ = eyes.zoomNormRect ?? CGRect(x: 0, y: 0, width: 999, height: 999)
                    let lx = min(max(min(x1, x2), 0), 919)
                    let ly = min(max(min(y1, y2), 0), 919)
                    let rx = min(max(max(x1, x2), lx + 80), 999)
                    let ry = min(max(max(y1, y2), ly + 80), 999)
                    let bw = rx - lx
                    let bh = ry - ly
                    let nextZ = CGRect(
                        x: baseZ.minX + (lx / 999.0) * baseZ.width,
                        y: baseZ.minY + (ly / 999.0) * baseZ.height,
                        width: min(999.0 - (baseZ.minX + (lx / 999.0) * baseZ.width), (bw / 999.0) * baseZ.width),
                        height: min(999.0 - (baseZ.minY + (ly / 999.0) * baseZ.height), (bh / 999.0) * baseZ.height)
                    )
                    eyes.setZoomNormRect(nextZ)
                    needCacheReset = true
                    if showCursor { FairyCursorOverlay.shared.showZoomBox(eyes.activeCaptureCGRect()) }
                    if !jsonMode { print("           [◎] MSR_ASE_CORE foveated zoom -> (\(Int(nextZ.minX)),\(Int(nextZ.minY)))-(\(Int(nextZ.maxX)),\(Int(nextZ.maxY))) [ASE=\(eyes.hwAseActive ? "ON" : "OFF")]") }
                    didAdaptiveZoom = true
                    break
                }
                if name == "unzoom" {
                    eyes.setZoomNormRect(nil)
                    needCacheReset = true
                    if showCursor { FairyCursorOverlay.shared.showZoomBox(nil) }
                    if !jsonMode { print("           [◎] Unzoomed -> full view") }
                    didAdaptiveZoom = true
                    break
                }
                if (name == "noop" || name == "wait") && adaptiveRes && !escalatedHiRes {
                    let (hiW, hiH) = computeAspectGrid(area: eyes.area, targetTokens: 240)
                    capW = hiW; capH = hiH; eyes.setOutputSize(w: capW, h: capH); escalatedHiRes = true; needCacheReset = true
                    if !jsonMode { print("           [↑] Adaptive zoom -> \(capW)x\(capH) on \(name)") }
                    didAdaptiveZoom = true
                    break
                }
                if ["click", "double", "double_click", "triple", "right", "middle"].contains(name),
                   let pt = hands.mappedPoint(args, 0) {
                    lastPointVerb = (name, pt)
                }
                if name == "double" || name == "double_click" { needsStabilize = true }
                if name == "key" && args.contains(where: { $0.lowercased() == "return" || $0.lowercased() == "enter" }) { needsStabilize = true }
                if name != "noop" && name != "wait" && name != "move" && name != "pause" { allPassive = false }
            } else {
                allPassive = false
            }

            if !dryRun {
                hands.perform(step)
                executedAny = true
                if parsed.count > 1 {
                    // Give AppKit/Calculator/TextEdit/Terminal enough settle room between chained > micro-actions
                    let gapUs: UInt32 = {
                        if case .text(_) = step { return 90_000 }
                        if case .event(let n, _, _) = step, n == "key" { return 90_000 }
                        return 65_000
                    }()
                    usleep(gapUs)
                }
            } else {
                hands.perform(step) // Dry-run fairy orb aim preview
            }
        }

        if hitTerminal { break }
        if didAdaptiveZoom {
            history.append(ril)
            continue
        }

        if !dryRun && executedAny {
            let tActDone = Clock.ms()
            lastActionDoneMs = tActDone
            var sawChange = true
            if fixedDelay {
                usleep(UInt32(max(20, stepDelayMs) * 1000))
                waitMsSum += Double(max(20, stepDelayMs))
            } else {
                let res = eyes.waitForRepaint(after: tActDone, maxWaitMs: Double(max(50, stepDelayMs)), stabilize: needsStabilize, checkAbort: AbortGuard.pollEsc)
                waitMsSum += res.ms
                sawChange = res.changed
            }

            // Auto-unzoom cleanly after executing a point action while zoomed (unless --sticky-zoom)
            if eyes.zoomNormRect != nil && !stickyZoom && lastPointVerb != nil {
                eyes.setZoomNormRect(nil)
                needCacheReset = true
                if showCursor { FairyCursorOverlay.shared.showZoomBox(nil) }
            }

            // Closed-loop OS AX hit verification: ALWAYS preserve exact valid RIL syntax («click!X,Y») in Steps:
            // so the model NEVER mimics invalid syntax like «click!AXButton:"2"», and append verified OS tags!
            let histItem: String = {
                var tags: [String] = []
                if !hands.lastActionHitSummary.isEmpty {
                    tags.append("hit:\"\(hands.lastActionHitSummary)\"")
                }
                if !hands.lastActionStatusTag.isEmpty {
                    tags.append(hands.lastActionStatusTag)
                }
                if let pv = lastPointVerb, let pid = eyes.targetPid {
                    if let post = LiveAXGrounder.hitTest(pid: pid, point: pv.pt), !post.value.isEmpty && post.value.count <= 20 && post.value != hands.lastActionHitSummary {
                        tags.append("val=\(post.value)")
                    }
                }
                return tags.isEmpty ? ril : "\(ril)[\(tags.joined(separator: ","))]"
            }()

            if ril == lastRawRil { repeatRawCount += 1 } else { lastRawRil = ril; repeatRawCount = 1 }

            // Check post-action OS AX state delta for reliable --plan advancement!
            var axStateChanged = false
            if !planSteps.isEmpty && useAxGround, let pid = eyes.targetPid {
                let postSnap = LiveAXGrounder.snapshot(pid: pid, area: eyes.area, taskHint: taskGoal, maxItems: 4, checkAbort: AbortGuard.pollEsc)
                axStateChanged = (postSnap.shortState != prevShortState) || (postSnap.stateLine != prevStateLine)
            }

            if !sawChange && !allPassive && !axStateChanged && !hands.lastActionConfirmedByAX {
                if ril == lastRilNoChange { repeatNoChangeCount += 1 }
                else { lastRilNoChange = ril; repeatNoChangeCount = 1 }
                // Only flag [NO_CHANGE] on repeated unchanged actions so subtle state clicks (like Calculator ×) aren't falsely flagged!
                history.append(repeatNoChangeCount >= 2 ? "\(histItem)[NO_CHANGE]" : histItem)
                if adaptiveRes && !escalatedHiRes && repeatNoChangeCount >= 2 {
                    let (hiW, hiH) = computeAspectGrid(area: eyes.area, targetTokens: 240)
                    capW = hiW; capH = hiH; eyes.setOutputSize(w: capW, h: capH); escalatedHiRes = true; needCacheReset = true
                    if !jsonMode { print("           [↑] Adaptive zoom -> \(capW)x\(capH) after repeated [NO_CHANGE]") }
                }
            } else {
                lastRilNoChange = ""
                repeatNoChangeCount = 0
                history.append(histItem)
                // Only advance --plan cursor on non-passive, non-repeated actions with verified AX or visual state change!
                if !planSteps.isEmpty && !allPassive && repeatRawCount == 1 && (axStateChanged || sawChange) && planCursor < planSteps.count - 1 {
                    planCursor += 1
                }
            }
        } else {
            history.append(ril)
        }
    }

    hands.letGo()
    let meanMs = totalMsSum / Double(max(1, stepsRun))
    let meanWaitMs = waitMsSum / Double(max(1, stepsRun))
    if !jsonMode {
        print("\n================ FLASHCUA-APPLE9 DESKTOP SUMMARY ================")
        print("  Status   : \(finalStatus)\(finalMessage.isEmpty ? "" : " — \(finalMessage)")")
        print(String(format: "  Steps    : %d | Mean infer: %.1f ms/step | Mean repaint settle: %.1f ms", stepsRun, meanMs, meanWaitMs))
        print("=================================================================")
    } else {
        let sum: [String: Any] = ["summary": true, "status": finalStatus, "message": finalMessage, "steps": stepsRun, "mean_ms": meanMs, "mean_wait_ms": meanWaitMs]
        if let jd = try? JSONSerialization.data(withJSONObject: sum), let js = String(data: jd, encoding: .utf8) {
            print(js)
        }
    }

    if showCursor { FairyCursorOverlay.shared.stop() }
    eyes.stopSync()
    client.stop()
    exit(finalStatus == "done" || (dryRun && stepsRun > 0) ? 0 : 2)
}

app.run()
}
}
