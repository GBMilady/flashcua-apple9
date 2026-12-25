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
        escape.append(c)
        if escape.count == 2 {
            switch c {
            case "n": escape = ""; return ("\n", false)
            case "t": escape = ""; return ("\t", false)
            case "r": escape = ""; return ("\r", false)
            case "u": return (nil, false)
            default:  escape = ""; return (String(c), false)
            }
        }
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
                if ["noop", "wait", "done", "fail", "clear"].contains(n) {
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
            let (s, done) = inString(c)
            if let s { word += s }
            if done {
                if inKeys { keys.append(word) } else { args.append(word) }
                word = ""; at = .args
            }
        case .typed:
            let (s, done) = inString(c)
            if let s { run += s }
            if done {
                if !run.isEmpty { out.append(.text(run)); run = "" }
                at = .after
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
    var units = (999.0, 999.0)
    let targetPid: pid_t?
    let postToPidOnly: Bool
    let dry: Bool
    let keepPointer: Bool
    static let mark: Int64 = 0x4C495645

    private let src = CGEventSource(stateID: .hidSystemState)
    private var at = CGPoint.zero
    private var heldKeys: [(String, CGKeyCode)] = []
    private var heldFlags: CGEventFlags = []
    private var mouseHeld = false

    init(area: @escaping () -> CGRect, targetPid: pid_t? = nil, postToPidOnly: Bool = false, dry: Bool = false, keepPointer: Bool = false) {
        self.area = area
        self.targetPid = targetPid
        self.postToPidOnly = postToPidOnly
        self.dry = dry
        self.keepPointer = keepPointer
        self.at = CGEvent(source: nil)?.location ?? .zero
        self.src?.localEventsSuppressionInterval = 0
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
        case "drag": return numbers(4...4, "X1,Y1,X2,Y2")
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
        case "type", "answer", "pause", "noop", "wait", "done", "fail", "clear": return nil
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
            if n == "drag", let p0 = mappedPoint(a, 0), let p1 = mappedPoint(a, 2) {
                return "drag(\(Int(p0.x.rounded())),\(Int(p0.y.rounded())) -> \(Int(p1.x.rounded())),\(Int(p1.y.rounded())))\(modStr)"
            }
            return "\(n)(\(a.joined(separator: ",")))\(modStr)"
        }
    }

    func perform(_ s: RilStep) {
        if dry { return }
        switch s {
        case .text(let t):
            ensureTargetFocused()
            typeUnicode(t)
        case .bad:
            break
        case .event(let name, let a, let held):
            let savedCursor = (keepPointer && !mouseHeld) ? CGEvent(source: nil)?.location : nil
            let f = flags(held).union(heldFlags)
            let body = { self.act(name, a, f) }
            if !held.isEmpty && name != "key" {
                hold(f, body)
            } else {
                body()
            }
            if let savedCursor, !mouseHeld,
               ["click", "right", "middle", "double", "double_click", "triple", "drag", "scroll"].contains(name) {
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
        guard let pid = targetPid, !postToPidOnly else { return }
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
        if postToPidOnly, let pid = targetPid {
            e.postToPid(pid)
        } else {
            e.post(tap: .cghidEventTap)
        }
    }

    private func gap(_ ms: Double) { usleep(UInt32(ms * 1000)) }

    private func mappedPoint(_ a: [String], _ i: Int) -> CGPoint? {
        guard a.count >= i + 2, let x = Double(a[i]), let y = Double(a[i + 1]) else { return nil }
        let r = area()
        // Strictly clamp to the captured target rect so clicks can NEVER escape bounds!
        let cx = r.minX + min(max(x, 0), units.0) / units.0 * max(1.0, r.width - 1.0)
        let cy = r.minY + min(max(y, 0), units.1) / units.1 * max(1.0, r.height - 1.0)
        return CGPoint(x: cx, y: cy)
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
            if !postToPidOnly {
                CGWarpMouseCursorPosition(p)
                CGAssociateMouseAndMouseCursorPosition(1)
            }
            mouse(.mouseMoved, .left, 0, f)
            gap(10)
        }
        for k in 1...n {
            mouse(d, b, Int64(k), f)
            gap(12)
            mouse(u, b, Int64(k), f)
            if k < n { gap(35) }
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
                if mouseHeld { glide(p, f) } else { at = p; mouse(.mouseMoved, .left, 0, f) }
            }
        case "mousedown":
            if let p = mappedPoint(a, 0) { at = p; mouse(.mouseMoved, .left, 0, f); gap(4) }
            mouse(.leftMouseDown, .left, 1, f)
            mouseHeld = true
        case "mouseup":
            if let p = mappedPoint(a, 0) { glide(p, f) }
            mouse(.leftMouseUp, .left, 1, f)
            mouseHeld = false
        case "drag":
            guard let p = mappedPoint(a, 0), let to = mappedPoint(a, 2) else { return }
            at = p; mouse(.mouseMoved, .left, 0, f); gap(5)
            mouse(.leftMouseDown, .left, 1, f); gap(12)
            for k in 1...12 {
                at = CGPoint(x: p.x + (to.x - p.x) * Double(k) / 12.0,
                             y: p.y + (to.y - p.y) * Double(k) / 12.0)
                mouse(.leftMouseDragged, .left, 1, f)
                gap(5)
            }
            gap(12)
            mouse(.leftMouseUp, .left, 1, f)
        case "scroll":
            guard let n = a.first.flatMap(Double.init) else { return }
            if let p = mappedPoint(a, 1) { at = p; mouse(.mouseMoved, .left, 0, f); gap(4) }
            let lines = Int32(min(max(n * 3.0, -300.0), 300.0))
            let e = CGEvent(scrollWheelEvent2Source: src, units: .line, wheelCount: 1, wheel1: lines, wheel2: 0, wheel3: 0)
            e?.location = at
            e?.flags = f
            post(e)
        case "type":
            if !a.isEmpty {
                ensureTargetFocused()
                typeUnicode(a.joined(separator: ","))
            }
        case "key":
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
        for (idx, line) in t.split(separator: "\n", omittingEmptySubsequences: false).enumerated() {
            if idx > 0 { tap(CGKeyCode(kVK_Return), []) }
            var u = Array(line.utf16)[...]
            while !u.isEmpty {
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

    private func glide(_ p: CGPoint, _ f: CGEventFlags) {
        let s = at
        for k in 1...10 {
            at = CGPoint(x: s.x + (p.x - s.x) * Double(k) / 10.0,
                         y: s.y + (p.y - s.y) * Double(k) / 10.0)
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
        let plain = k.filter { DesktopHands.modifiers[$0.lowercased()] == nil }
        for x in plain {
            if let c = DesktopHands.codes[x.lowercased()] {
                tap(c, f)
            } else if let (c, shift) = DesktopHands.character(x) {
                tap(c, shift ? f.union(.maskShift) : f)
            } else {
                typeUnicode(x)
            }
        }
    }

    static func expandKeyArgs(_ a: [String]) -> [String] {
        var out: [String] = []
        for raw in a {
            if raw.count > 1 && raw.contains("+") {
                for part in raw.split(separator: "+") {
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

    struct SnapshotResult {
        let stateLine: String        // Live readouts + window title (placed right before Next: for max recency!)
        let uiLine: String           // Task-filtered clickable UI["label"@(X,Y) ...]
        let coordsToLabel: [(x: Int, y: Int, label: String)]
    }

    static func snapshot(pid: pid_t, area: CGRect, taskHint: String = "", maxItems: Int = 18) -> SnapshotResult {
        let empty = SnapshotResult(stateLine: "", uiLine: "", coordsToLabel: [])
        guard AXIsProcessTrusted(), area.width > 10, area.height > 10 else { return empty }
        let appEl = AXUIElementCreateApplication(pid)
        guard let wins = attr(appEl, kAXWindowsAttribute) as? [AXUIElement], !wins.isEmpty else { return empty }

        // Match exact AXWindow closest to captured SCWindow rect
        var bestWin = wins[0]
        var bestDist = Double.greatestFiniteMagnitude
        for w in wins {
            if let p = pt(w, kAXPositionAttribute), let s = sz(w, kAXSizeAttribute) {
                let d = hypot(p.x - area.minX, p.y - area.minY) + hypot(s.width - area.width, s.height - area.height)
                if d < bestDist { bestDist = d; bestWin = w }
            }
        }

        // Tokenize task keywords for relevance scoring (keeps AX suffix compact <80 tokens!)
        let stopWords: Set<String> = ["the", "and", "for", "with", "that", "this", "from", "into", "then", "once", "until", "click", "double", "type", "press", "using", "output", "done", "call", "wait", "your", "when", "what", "visible", "screen", "window", "button", "buttons", "field", "input", "area", "scroll", "down", "inside", "named", "open", "exact", "show", "shown", "page", "command", "bold", "select", "all"]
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
        let wantsUrlBar = taskHint.lowercased().contains("url") || taskHint.lowercased().contains("address bar")

        let winTitle = str(bestWin, kAXTitleAttribute)
        var readouts: [String] = []
        struct Cand { let score: Int; let order: Int; let entry: String; let x: Int; let y: Int; let label: String }
        var cands: [Cand] = []
        var seen: Set<String> = []
        var visited = 0

        let interactiveRoles: Set<String> = [
            "AXButton", "AXCheckBox", "AXRadioButton", "AXTextField", "AXSearchField",
            "AXTextArea", "AXComboBox", "AXPopUpButton", "AXMenuButton", "AXMenuItem",
            "AXLink", "AXRow", "AXOutlineRow", "AXCell", "AXTab", "AXDisclosureTriangle"
        ]

        func walk(_ el: AXUIElement, depth: Int, inWeb: Bool) {
            if depth > (inWeb ? 14 : 11) || visited >= 700 { return }
            visited += 1
            let role = str(el, kAXRoleAttribute)
            let nowInWeb = inWeb || role == "AXWebArea"

            if role == "AXStaticText" && readouts.count < 3 {
                let d = str(el, kAXDescriptionAttribute)
                let v = str(el, kAXValueAttribute)
                if !d.isEmpty && !v.isEmpty && v.count <= 40 {
                    let cleanD = d.replacingOccurrences(of: "\"", with: "'")
                    let cleanV = v.replacingOccurrences(of: "\"", with: "'").replacingOccurrences(of: "\n", with: " ")
                    readouts.append("\(cleanD)=\"\(cleanV)\"")
                }
            }

            let isFinderIcon = (role == "AXGroup" || role == "AXImage") && !str(el, "AXFilename").isEmpty
            if (interactiveRoles.contains(role) || isFinderIcon),
               let p = pt(el, kAXPositionAttribute), let s = sz(el, kAXSizeAttribute),
               s.width >= 6 && s.height >= 6 {
                let cx = p.x + s.width * 0.5
                let cy = p.y + s.height * 0.5
                if cx >= area.minX && cx <= area.maxX && cy >= area.minY && cy <= area.maxY {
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
                    let isChromeNoise = ["close", "minimize", "zoom", "full screen", "sidebar", "back", "forward", "share", "new tab", "show tab overview"].contains(low)
                        || (!wantsUrlBar && (low.contains("smart search") || low.contains("address and search")))
                    if !label.isEmpty && !isChromeNoise {
                        let nx = Int(min(999, max(0, ((cx - area.minX) / max(1.0, area.width - 1.0) * 999.0).rounded())))
                        let ny = Int(min(999, max(0, ((cy - area.minY) / max(1.0, area.height - 1.0) * 999.0).rounded())))
                        let clean = label.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "\"", with: "'")
                        let clipped = clean.count > 26 ? String(clean.prefix(26)) : clean
                        let entry = "\"\(clipped)\"@(\(nx),\(ny))"
                        if !seen.contains(entry) {
                            seen.insert(entry)
                            var score = 0
                            for term in taskTerms {
                                if low == term { score += 10 }
                                else if term.count >= 2 && low.contains(term) { score += 5 }
                            }
                            if nowInWeb && (role == "AXSearchField" || role == "AXTextField") { score += 4 }
                            if isFinderIcon || role == "AXRow" || role == "AXOutlineRow" { score += 2 }
                            if score > 0 {
                                cands.append(Cand(score: score, order: cands.count, entry: entry, x: nx, y: ny, label: clipped))
                            }
                        }
                    }
                }
            }

            if let ch = attr(el, kAXChildrenAttribute) as? [AXUIElement] {
                for c in ch { walk(c, depth: depth + 1, inWeb: nowInWeb) }
            }
        }

        walk(bestWin, depth: 0, inWeb: false)

        cands.sort { ($0.score != $1.score) ? ($0.score > $1.score) : ($0.order < $1.order) }
        let topCands = Array(cands.prefix(maxItems))

        var stateParts: [String] = []
        if !winTitle.isEmpty {
            let ct = winTitle.count > 44 ? String(winTitle.prefix(44)) : winTitle
            stateParts.append("Win:\"\(ct)\"")
        }
        stateParts.append(contentsOf: readouts)
        let stateLine = stateParts.isEmpty ? "" : "State: " + stateParts.joined(separator: " ")

        var uiLine = ""
        if !topCands.isEmpty {
            let uiList = topCands.map { $0.entry }.joined(separator: " ")
            let clippedUI = uiList.count > 320 ? String(uiList.prefix(320)) : uiList
            uiLine = "UI[\(clippedUI)]"
        }
        return SnapshotResult(
            stateLine: stateLine,
            uiLine: uiLine,
            coordsToLabel: topCands.map { ($0.x, $0.y, $0.label) }
        )
    }

    static func nearestLabel(_ c2l: [(x: Int, y: Int, label: String)], rx: Double, ry: Double) -> String? {
        var best: (d: Double, label: String)?
        for item in c2l {
            let d = hypot(Double(item.x) - rx, Double(item.y) - ry)
            if d <= 45.0 && (best == nil || d < best!.d) { best = (d, item.label) }
        }
        return best?.label
    }
}

// MARK: - Live ScreenCaptureKit Eyes (Window OR Display, Hardware MSR_ASE_CORE + ROI Histogram)

final class DesktopEyes: NSObject, SCStreamOutput, SCStreamDelegate {
    private(set) var w: Int
    private(set) var h: Int
    private var stream: SCStream?
    private let q = DispatchQueue(label: "flashcua.desktop.eyes", qos: .userInteractive)
    private let cond = NSCondition()
    private var scaledBGRA: [UInt8]
    private var latestRGB: [UInt8]
    private var prevRGB: [UInt8]
    private var latestHist = [UInt32](repeating: 0, count: 384)
    private var prevHist   = [UInt32](repeating: 0, count: 384)
    private var hasHwHist = false
    private(set) var hwMsrActive = false
    private(set) var hwAseActive = false
    private var msrCtx: OpaquePointer?
    var roiNorm: (x: Int, y: Int, w: Int, h: Int)? = nil // Optional 0..999 hardware ROI for IosaColorManager histogram!
    private var frameSeq: Int = 0
    private var frameTimeMs: Double = 0.0
    var area: CGRect = .zero
    var targetLabel: String = ""
    var targetPid: pid_t? = nil

    init(w: Int, h: Int, enableMsr: Bool = true) {
        self.w = w
        self.h = h
        self.scaledBGRA = [UInt8](repeating: 0, count: w * h * 4)
        self.latestRGB = [UInt8](repeating: 0, count: w * h * 3)
        self.prevRGB = [UInt8](repeating: 0, count: w * h * 3)
        self.msrCtx = enableMsr ? fcua_msr_create() : nil
        self.hwMsrActive = (self.msrCtx != nil)
    }

    deinit {
        if let ctx = msrCtx { fcua_msr_destroy(ctx) }
    }

    func setOutputSize(w newW: Int, h newH: Int) {
        cond.lock()
        defer { cond.unlock() }
        if w == newW && h == newH { return }
        w = newW
        h = newH
        scaledBGRA = [UInt8](repeating: 0, count: newW * newH * 4)
        latestRGB = [UInt8](repeating: 0, count: newW * newH * 3)
        prevRGB = [UInt8](repeating: 0, count: newW * newH * 3)
        frameSeq = 0
    }

    func start(windowQuery: String?, windowID: CGWindowID?, displayIndex: Int?) async throws {
        let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
        let filter: SCContentFilter
        if let wid = windowID {
            guard let win = content.windows.first(where: { $0.windowID == wid }) else {
                throw NSError(domain: "FlashCUA", code: 1, userInfo: [NSLocalizedDescriptionKey: "Window ID \(wid) not found"])
            }
            area = win.frame
            targetPid = win.owningApplication?.processID
            targetLabel = "Window[\(win.windowID)] \(win.owningApplication?.applicationName ?? "?") — \"\(win.title ?? "")\" (\(Int(area.width))x\(Int(area.height)) at \(Int(area.minX)),\(Int(area.minY)))"
            filter = SCContentFilter(desktopIndependentWindow: win)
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
            area = win.frame
            targetPid = win.owningApplication?.processID
            targetLabel = "Window[\(win.windowID)] \(win.owningApplication?.applicationName ?? "?") — \"\(win.title ?? "")\" (\(Int(area.width))x\(Int(area.height)) at \(Int(area.minX)),\(Int(area.minY)))"
            filter = SCContentFilter(desktopIndependentWindow: win)
        } else {
            let displays = content.displays
            guard !displays.isEmpty else {
                throw NSError(domain: "FlashCUA", code: 3, userInfo: [NSLocalizedDescriptionKey: "No capturable displays found"])
            }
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

        // Preserve exact source aspect ratio in SCStream so macOS 14 emits ZERO black letterbox bars!
        let maxDim = 1280.0
        let scale = min(1.0, maxDim / max(area.width, area.height))
        let srcW = max(64, (Int((area.width * scale).rounded()) / 2) * 2)
        let srcH = max(64, (Int((area.height * scale).rounded()) / 2) * 2)

        let cfg = SCStreamConfiguration()
        cfg.width = srcW
        cfg.height = srcH
        cfg.scalesToFit = true
        cfg.pixelFormat = kCVPixelFormatType_32BGRA
        cfg.colorSpaceName = CGColorSpace.sRGB
        cfg.minimumFrameInterval = CMTime(value: 1, timescale: 60)
        cfg.queueDepth = 3
        cfg.showsCursor = true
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

        let ts = Clock.ms()
        let srcW = CVPixelBufferGetWidth(pb)
        let srcH = CVPixelBufferGetHeight(pb)

        cond.lock()
        var didHwMsr = false
        if let ctx = msrCtx, let surf = CVPixelBufferGetIOSurface(pb)?.takeUnretainedValue() {
            var rx = 0, ry = 0, rw = 0, rh = 0
            if let rn = roiNorm {
                rx = Int(Double(rn.x) / 999.0 * Double(srcW))
                ry = Int(Double(rn.y) / 999.0 * Double(srcH))
                rw = max(8, Int(Double(rn.w) / 999.0 * Double(srcW)))
                rh = max(8, Int(Double(rn.h) / 999.0 * Double(srcH)))
            }
            var usedAse = false
            let rc: Int32 = latestRGB.withUnsafeMutableBufferPointer { rgbBuf in
                latestHist.withUnsafeMutableBufferPointer { histBuf in
                    fcua_msr_scale_bgra_to_rgb_and_hist(
                        ctx, surf, Int32(w), Int32(h),
                        Int32(rx), Int32(ry), Int32(rw), Int32(rh),
                        rgbBuf.baseAddress, histBuf.baseAddress, &usedAse
                    )
                }
            }
            if rc == 0 {
                didHwMsr = true
                hwAseActive = usedAse
                hasHwHist = latestHist.contains(where: { $0 != 0 })
            }
        }
        if !didHwMsr {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            if let base = CVPixelBufferGetBaseAddress(pb) {
                let srcStride = CVPixelBufferGetBytesPerRow(pb)
                scaledBGRA.withUnsafeMutableBufferPointer { dstB in
                    var srcBuf = vImage_Buffer(data: base, height: vImagePixelCount(srcH), width: vImagePixelCount(srcW), rowBytes: srcStride)
                    var dstBuf = vImage_Buffer(data: dstB.baseAddress!, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
                    vImageScale_ARGB8888(&srcBuf, &dstBuf, nil, vImage_Flags(kvImageNoFlags))

                    latestRGB.withUnsafeMutableBufferPointer { rgbBuf in
                        var outRGB = vImage_Buffer(data: rgbBuf.baseAddress!, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 3)
                        vImageConvert_BGRA8888toRGB888(&dstBuf, &outRGB, vImage_Flags(kvImageNoFlags))
                    }
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
            hasHwHist = false
        }
        frameSeq += 1
        frameTimeMs = ts
        cond.broadcast()
        cond.unlock()
    }

    func grabFrame(after minTimeMs: Double, timeoutMs: Double = 600.0) -> (rgb: [UInt8], capMs: Double)? {
        let deadline = Date(timeIntervalSinceNow: timeoutMs / 1000.0)
        cond.lock()
        defer { cond.unlock() }
        while true {
            if frameSeq > 0 && frameTimeMs >= minTimeMs {
                let out = latestRGB
                prevRGB = out
                if hasHwHist { prevHist = latestHist }
                return (out, max(0.0, frameTimeMs - minTimeMs))
            }
            if !cond.wait(until: deadline) { break }
        }
        if frameSeq > 0 {
            let out = latestRGB
            prevRGB = out
            if hasHwHist { prevHist = latestHist }
            return (out, max(0.0, Clock.ms() - minTimeMs))
        }
        return nil
    }

    // Change-triggered adaptive settle wakeup: uses Apple Silicon IosaColorManager 3x128-bin
    // hardware ROI histogram L1 delta (0.1 us CPU, exact single-glyph sensitivity, 0% GPU!)
    // with automatic pixel-diff fallback. When stabilize=true (Return/double!), waits for quiet window!
    func waitForRepaint(after actionDoneMs: Double, maxWaitMs: Double, stabilize: Bool = false) -> (ms: Double, changed: Bool) {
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
            if frameSeq > 0 && frameTimeMs >= actionDoneMs {
                var frameChanged = false
                if hasHwHist {
                    let l1 = latestHist.withUnsafeBufferPointer { a in
                        lastHistSnap.withUnsafeBufferPointer { b in
                            fcua_msr_hist_l1_diff(a.baseAddress, b.baseAddress)
                        }
                    }
                    // Exact hardware IosaColorManager L1 delta (0 noise on static regions; >=6 catches even subtle 1px border highlights!)
                    if l1 >= 6 { frameChanged = true }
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
            let waitUntil = stabilize ? min(deadline, Date(timeIntervalSinceNow: 0.08)) : deadline
            _ = cond.wait(until: waitUntil)
            if Date() >= deadline { break }
            if stabilize && sawChange && (Clock.ms() - lastChangeMs) >= quietMs { break }
        }
        cond.unlock()
        if sawChange && !stabilize {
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

        guard let line = readLineSync(), line.contains("\"ready\":true") else {
            throw NSError(domain: "FlashCUA", code: 10, userInfo: [NSLocalizedDescriptionKey: "flashcua_engine failed to initialize"])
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

    func infer(w: Int, h: Int, rgb: [UInt8], postNote: String? = nil, resetCache: Bool = false) -> [String: Any]? {
        let noteBytes = postNote.map { Data($0.utf8) } ?? Data()
        // flags bit 0 = reset temporal cache; bit 1 = fast post-image suffix note (0 ms Chunk-0 re-prefill!)
        let flags: UInt32 = (resetCache ? 1 : 0) | 2
        var hdr: [UInt32] = [0x46435541, UInt32(w), UInt32(h), flags, UInt32(noteBytes.count)]
        let fh = inPipe.fileHandleForWriting
        fh.write(Data(bytes: &hdr, count: 20))
        if !noteBytes.isEmpty { fh.write(noteBytes) }
        rgb.withUnsafeBytes { raw in
            fh.write(Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: raw.baseAddress!), count: raw.count, deallocator: .none))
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

// MARK: - CLI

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
      --keep-pointer           Snap cursor back to user position after clicks (default: on for --window)
      --no-keep-pointer        Leave cursor where FlashCUA clicked
      --post-to-pid            Send CGEvents directly to target window PID without moving global cursor
      --json                   Emit one JSON record per step on stdout

    Engine options:
      --size <WxH>             Explicit VLM input resolution (default: auto aspect-matched ~240 tokens)
      --adaptive-res           Start at fast ~112-token aspect-matched grid and auto-zoom to ~240 tokens on noop/retry
      --rlt <K>                Active-cell Sparse-RLT budget (default: auto ~20% of grid; 0 = dense)
      --no-ax                  Disable live AXUIElement hybrid control grounding (default: ON for --window)
      --no-msr                 Disable Apple Silicon MSR_ASE_CORE (0x09b) hardware scaler & ROI histogram
      --roi <X,Y,W,H>          Normalized 0..999 ROI for hardware IosaColorManager change histogram
      --no-row-ckpt            Disable GPU-resident top-row KV/GDN checkpoints
      --mmproj-ane             Run vision encoder on H15 ANE MIL (Patch 0096 GGML_ANE_ASYNC_PIPE)
      --max-tok <N>            Max tokens per RIL command (default: 64)
      --think <N>              Enable bounded micro-CoT budget (e.g. 96) for stateful multi-step tasks (default: 0 = reflex)
      --no-draft               Disable DFlash2 speculative decoding
      --drafter <path>         Custom DFlash2 drafter GGUF
      --mmproj <path>          Custom mmproj GGUF
      --model <path>           Custom target model GGUF
      --save-frames <dir>      Save each captured frame as PPM for inspection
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
func computeAspectGrid(area: CGRect, targetTokens: Int) -> (Int, Int) {
    let aspect = max(0.35, min(3.0, Double(area.width) / max(1.0, Double(area.height))))
    let gw = max(6, min(28, Int((sqrt(Double(targetTokens) * aspect)).rounded())))
    let gh = max(6, min(24, Int((Double(targetTokens) / Double(gw)).rounded())))
    return (gw * 32, gh * 32)
}
let initialDims = explicitSize?.split(separator: "x").compactMap { Int($0) }
var capW = (initialDims?.count == 2) ? initialDims![0] : (adaptiveRes ? 448 : 640)
var capH = (initialDims?.count == 2) ? initialDims![1] : (adaptiveRes ? 256 : 384)
let windowQuery = opt("window")
let windowID = opt("window-id").flatMap { UInt32($0) }
let displayIndex = opt("display").flatMap { Int($0) }
let dryRun = hasFlag("dry-run")
let confirmEach = hasFlag("confirm")
let runOnce = hasFlag("once")
let jsonMode = hasFlag("json")
let maxSteps = runOnce ? 1 : (Int(opt("max-steps") ?? "20") ?? 20)
let stepDelayMs = Int(opt("step-delay-ms") ?? "250") ?? 250
let fixedDelay = hasFlag("fixed-delay")
let postToPidOnly = hasFlag("post-to-pid")
let keepPointer = hasFlag("no-keep-pointer") ? false : (hasFlag("keep-pointer") || windowQuery != nil || windowID != nil)
let saveFramesDir = opt("save-frames")

let useAxGround = !hasFlag("no-ax") && (windowQuery != nil || windowID != nil)
let useHwMsr = !hasFlag("no-msr")
let roiSpec: (x: Int, y: Int, w: Int, h: Int)? = opt("roi").flatMap { s in
    let p = s.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    return p.count == 4 ? (p[0], p[1], p[2], p[3]) : nil
}
let defaultEnginePath = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent().appendingPathComponent("flashcua_engine").path
let enginePath = opt("engine") ?? defaultEnginePath
let rltBudget = explicitRlt ?? (adaptiveRes ? "32" : "48")
let maxTok = opt("max-tok") ?? "64"
let thinkBudget = opt("think") ?? "0"
let noDraft = hasFlag("no-draft")
let useMmprojAne = hasFlag("mmproj-ane")
let drafterPath = opt("drafter")
let mmprojPath = opt("mmproj") ?? "/Volumes/External NVMe/Models/mmproj-Qwen4-35B-A3B-F16.gguf"
let modelPath = opt("model")

let thinkNote = (Int(thinkBudget) ?? 0) > 0 ? "\nKeep <think> to 1 brief sentence checking current State vs Done, then output «...»." : ""
let desktopSysPrompt = """
macOS desktop agent. Output ONLY ONE RIL command in « » per screenshot. No prose.
Coords X,Y in 0..999 (0,0 top-left, 999,999 bottom-right).
Commands: «click!X,Y» «double!X,Y» «right!X,Y» «middle!X,Y» «move!X,Y» «drag!X1,Y1,X2,Y2» «scroll!N,X,Y» (N<0 down, N>0 up) «type!"text"» «key!cmd,a» «noop!» «done!"summary"» «fail!"reason"»
When UI["label"@(X,Y)] coordinates are listed, use those exact X,Y centers for matching controls.
Act only on visible elements. NEVER call «done!» until EVERY step of the task is visibly complete on screen.\(thinkNote)
"""

let activity = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical], reason: "FlashCUA-Apple9 Desktop CUA")
_ = activity

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
MainActor.assumeIsolated { DesktopHands.readLayout() }

// Global ESC emergency stop monitor (ignores our own synthetic events!)
let abortLock = NSLock()
var abortedByUser = false
func isAborted() -> Bool { abortLock.lock(); defer { abortLock.unlock() }; return abortedByUser }
func triggerAbort() { abortLock.lock(); abortedByUser = true; abortLock.unlock() }

NSEvent.addGlobalMonitorForEvents(matching: .keyDown) { ev in
    if ev.keyCode == 53 && ev.cgEvent?.getIntegerValueField(.eventSourceUserData) != DesktopHands.mark {
        fputs("\n[flashcua_desktop] EMERGENCY STOP (ESC pressed)!\n", stderr)
        triggerAbort()
    }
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

let eyes = DesktopEyes(w: capW, h: capH, enableMsr: useHwMsr)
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

    let hands = DesktopHands(area: { eyes.area }, targetPid: eyes.targetPid, postToPidOnly: postToPidOnly, dry: dryRun, keepPointer: keepPointer)

    // Activate target window app once at startup (when not dry-run / post-to-pid) so even the
    // very first click registers directly on macOS controls instead of being eaten by focus activation.
    if !dryRun && !postToPidOnly, let pid = eyes.targetPid {
        DispatchQueue.main.sync {
            _ = NSRunningApplication(processIdentifier: pid)?.activate(options: [])
        }
        usleep(120_000)
    }

    if !jsonMode {
        print("FlashCUA-Apple9 Live Desktop CUA")
        print("  Target  : \(eyes.targetLabel)")
        print("  Input   : \(capW)x\(capH) | RLT=\(rltBudget) | AX=\(useAxGround ? "ON" : "OFF") | MSR_HW=\(eyes.hwMsrActive ? "ON" : "OFF") | max_steps=\(maxSteps) | dry_run=\(dryRun)")
        print("  Task    : \(taskGoal)")
        print("  Safety  : Press ESC anytime for immediate emergency stop")
    }

    if let saveFramesDir {
        try? FileManager.default.createDirectory(atPath: saveFramesDir, withIntermediateDirectories: true)
    }

    var history: [String] = []
    var totalMsSum = 0.0
    var waitMsSum = 0.0
    var stepsRun = 0
    var finalStatus = "max_steps"
    var finalMessage = ""
    var escalatedHiRes = false
    var lastRilNoChange = ""
    var repeatNoChangeCount = 0

    usleep(120_000) // Let SCStream deliver initial clean frame

    for stepIdx in 1...maxSteps {
        if isAborted() {
            hands.letGo()
            finalStatus = "aborted"
            break
        }

        let tCapStart = Clock.ms()
        guard let frame = eyes.grabFrame(after: stepIdx == 1 ? 0 : tCapStart - 5.0) else {
            fputs("[flashcua_desktop] ERROR: ScreenCaptureKit frame timeout\n", stderr)
            finalStatus = "capture_timeout"
            break
        }

        if let saveFramesDir {
            let ppmPath = "\(saveFramesDir)/step_\(String(format: "%02d", stepIdx)).ppm"
            var ppmData = Data("P6\n\(capW) \(capH)\n255\n".utf8)
            ppmData.append(contentsOf: frame.rgb)
            try? ppmData.write(to: URL(fileURLWithPath: ppmPath))
        }

        // Ultra-terse post-image action history + task-filtered live AXUIElement control map (<80 tok, 0 ms Chunk-0 re-prefill!)
        // Place UI[...] -> Done:[semantic labels] -> State:[live readouts] right before Next: for max recency!
        var axSnap = LiveAXGrounder.SnapshotResult(stateLine: "", uiLine: "", coordsToLabel: [])
        if useAxGround, let pid = eyes.targetPid {
            axSnap = LiveAXGrounder.snapshot(pid: pid, area: eyes.area, taskHint: taskGoal)
            if hasFlag("debug-ax") && !jsonMode {
                print("           [AX] \(axSnap.stateLine) | \(axSnap.uiLine)")
            }
        }
        var postNote = ""
        if !axSnap.uiLine.isEmpty { postNote += "\n\(axSnap.uiLine)" }
        if !history.isEmpty {
            postNote += "\nDone: \(history.suffix(8).joined(separator: " > "))"
            if repeatNoChangeCount >= 2 {
                postNote += "\nNote: previous action had NO effect on screen; re-check screenshot/UI coords and try a different action."
            }
        }
        if !axSnap.stateLine.isEmpty { postNote += "\n\(axSnap.stateLine)" }
        postNote += "\nNext:"

        guard let res = client.infer(w: capW, h: capH, rgb: frame.rgb, postNote: postNote, resetCache: false),
              let ril = res["ril"] as? String else {
            fputs("[flashcua_desktop] ERROR: inference failed\n", stderr)
            finalStatus = "infer_error"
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
        let firstStep = parsed.first
        let errMsg = firstStep.flatMap { DesktopHands.problem($0) }
        let desc = firstStep.map { hands.describe($0) } ?? "UNPARSED"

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
                capW = hiW; capH = hiH; eyes.setOutputSize(w: capW, h: capH); escalatedHiRes = true
                if !jsonMode { print("           [↑] Adaptive zoom -> \(capW)x\(capH)") }
                usleep(60_000)
            }
            continue
        }

        guard let step = firstStep else {
            history.append("\(ril)[ERR:unparsed]")
            continue
        }

        // Check terminal / noop events
        if case .event(let name, let args, _) = step {
            if name == "done" {
                hands.letGo()
                finalStatus = "done"
                finalMessage = args.first ?? ""
                break
            }
            if name == "fail" {
                hands.letGo()
                finalStatus = "fail"
                finalMessage = args.first ?? ""
                break
            }
            if (name == "noop" || name == "wait") && adaptiveRes && !escalatedHiRes {
                let (hiW, hiH) = computeAspectGrid(area: eyes.area, targetTokens: 240)
                capW = hiW; capH = hiH; eyes.setOutputSize(w: capW, h: capH); escalatedHiRes = true
                if !jsonMode { print("           [↑] Adaptive zoom -> \(capW)x\(capH) on \(name)") }
                usleep(60_000)
                history.append(ril)
                continue
            }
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

        if !dryRun {
            hands.perform(step)
            let tActDone = Clock.ms()
            let needsStabilize: Bool = {
                if case .event(let name, let args, _) = step {
                    if name == "double" || name == "double_click" { return true }
                    if name == "key" && args.contains(where: { $0.lowercased() == "return" || $0.lowercased() == "enter" }) { return true }
                }
                return false
            }()
            var sawChange = true
            if fixedDelay {
                usleep(UInt32(max(20, stepDelayMs) * 1000))
                waitMsSum += Double(max(20, stepDelayMs))
            } else {
                let res = eyes.waitForRepaint(after: tActDone, maxWaitMs: Double(max(50, stepDelayMs)), stabilize: needsStabilize)
                waitMsSum += res.ms
                sawChange = res.changed
            }
            let isPassive: Bool = {
                if case .event(let name, _, _) = step { return name == "noop" || name == "wait" || name == "move" }
                return false
            }()
            let histItem: String = {
                if case .event(let name, let a, _) = step, a.count >= 2,
                   let rx = Double(a[0]), let ry = Double(a[1]),
                   let lbl = LiveAXGrounder.nearestLabel(axSnap.coordsToLabel, rx: rx, ry: ry) {
                    return "\(name)(\"\(lbl)\")"
                }
                return ril
            }()
            if !sawChange && !isPassive {
                if ril == lastRilNoChange { repeatNoChangeCount += 1 }
                else { lastRilNoChange = ril; repeatNoChangeCount = 1 }
                // Only flag [NO_CHANGE] on repeated unchanged actions so subtle state clicks (like Calculator ×) aren't falsely flagged!
                history.append(repeatNoChangeCount >= 2 ? "\(histItem)[NO_CHANGE]" : histItem)
                if adaptiveRes && !escalatedHiRes && repeatNoChangeCount >= 2 {
                    let (hiW, hiH) = computeAspectGrid(area: eyes.area, targetTokens: 240)
                    capW = hiW; capH = hiH; eyes.setOutputSize(w: capW, h: capH); escalatedHiRes = true
                    if !jsonMode { print("           [↑] Adaptive zoom -> \(capW)x\(capH) after repeated [NO_CHANGE]") }
                    usleep(60_000)
                }
            } else {
                lastRilNoChange = ""
                repeatNoChangeCount = 0
                history.append(histItem)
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

    eyes.stop()
    client.stop()
    exit(finalStatus == "done" || (dryRun && stepsRun > 0) ? 0 : 2)
}

app.run()
