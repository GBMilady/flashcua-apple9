// flashcua_ax.swift — Zero-Popup macOS Accessibility (AXUIElement) Window & Ground-Truth Helper
//
// Replaces osascript/AppleEvents in test & automation harnesses so macOS NEVER pops per-app
// "wants to control <App>" TCC Automation dialogs. Uses ONLY already-granted Accessibility
// (AXUIElement) + NSWorkspace + CGWindowListCopyWindowInfo (100% public macOS APIs).
//
// Subcommands:
//   flashcua_ax open <AppName> [--arg <path-or-url>] [--x N --y N --w N --h N] [--new]
//   flashcua_ax move <AppName> --x N --y N [--w N --h N]
//   flashcua_ax read <AppName> [--window-id N] [--max-depth N]
//   flashcua_ax close <AppName> [--window-id N] [--quit]
//   flashcua_ax monitor2   (prints Monitor #2 global CG frame x y w h)

import AppKit
import ApplicationServices
import CoreGraphics
import Foundation

let args = Array(CommandLine.arguments.dropFirst())
func opt(_ name: String) -> String? {
    args.lastIndex(of: "--" + name).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }
}
func hasFlag(_ name: String) -> Bool { args.contains("--" + name) }

func axAttr(_ el: AXUIElement, _ name: String) -> AnyObject? {
    var val: AnyObject?
    let err = AXUIElementCopyAttributeValue(el, name as CFString, &val)
    return err == .success ? val : nil
}

func axString(_ el: AXUIElement, _ name: String) -> String? {
    axAttr(el, name) as? String
}

func axPoint(_ el: AXUIElement, _ name: String) -> CGPoint? {
    guard let val = axAttr(el, name), CFGetTypeID(val) == AXValueGetTypeID() else { return nil }
    var pt = CGPoint.zero
    return AXValueGetValue(val as! AXValue, .cgPoint, &pt) ? pt : nil
}

func axSize(_ el: AXUIElement, _ name: String) -> CGSize? {
    guard let val = axAttr(el, name), CFGetTypeID(val) == AXValueGetTypeID() else { return nil }
    var sz = CGSize.zero
    return AXValueGetValue(val as! AXValue, .cgSize, &sz) ? sz : nil
}

func setAxPoint(_ el: AXUIElement, _ pt: CGPoint) {
    var p = pt
    if let v = AXValueCreate(.cgPoint, &p) {
        AXUIElementSetAttributeValue(el, kAXPositionAttribute as CFString, v)
    }
}

func setAxSize(_ el: AXUIElement, _ sz: CGSize) {
    var s = sz
    if let v = AXValueCreate(.cgSize, &s) {
        AXUIElementSetAttributeValue(el, kAXSizeAttribute as CFString, v)
    }
}

func appURL(named name: String) -> URL? {
    if FileManager.default.fileExists(atPath: name) { return URL(fileURLWithPath: name) }
    if let u = NSWorkspace.shared.urlForApplication(withBundleIdentifier: name) { return u }
    let candidates = [
        "/System/Applications/\(name).app",
        "/System/Applications/Utilities/\(name).app",
        "/System/Library/CoreServices/\(name).app",
        "/Applications/\(name).app",
        "\(FileManager.default.homeDirectoryForCurrentUser.path)/Applications/\(name).app"
    ]
    for c in candidates where FileManager.default.fileExists(atPath: c) {
        return URL(fileURLWithPath: c)
    }
    return nil
}

func runningApp(named name: String) -> NSRunningApplication? {
    let q = name.lowercased()
    return NSWorkspace.shared.runningApplications.first { app in
        (app.localizedName?.lowercased() == q) || (app.bundleIdentifier?.lowercased() == q)
    }
}

func cgWindows(for pid: pid_t) -> [(id: CGWindowID, rect: CGRect, title: String)] {
    guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
        return []
    }
    var out: [(CGWindowID, CGRect, String)] = []
    for info in list {
        guard let ownerPid = info[kCGWindowOwnerPID as String] as? pid_t, ownerPid == pid,
              let layer = info[kCGWindowLayer as String] as? Int, layer == 0,
              let num = info[kCGWindowNumber as String] as? CGWindowID,
              let b = info[kCGWindowBounds as String] as? [String: Any],
              let rect = CGRect(dictionaryRepresentation: b as CFDictionary),
              rect.width >= 100 && rect.height >= 100 else { continue }
        let title = (info[kCGWindowName as String] as? String) ?? ""
        out.append((num, rect, title))
    }
    return out
}

func axWindows(for pid: pid_t) -> [AXUIElement] {
    let appEl = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(appEl, 0.25)
    return (axAttr(appEl, kAXWindowsAttribute) as? [AXUIElement]) ?? []
}

func matchAxWindow(for pid: pid_t, windowID: CGWindowID?) -> AXUIElement? {
    let wins = axWindows(for: pid)
    guard !wins.isEmpty else { return nil }
    guard let wid = windowID else {
        return wins.first
    }
    guard let cg = cgWindows(for: pid).first(where: { $0.id == wid }) else {
        return nil // Fail loudly when an explicit --window-id is not found!
    }
    var best: AXUIElement? = nil
    var bestDist = Double.greatestFiniteMagnitude
    for w in wins {
        if let p = axPoint(w, kAXPositionAttribute), let s = axSize(w, kAXSizeAttribute) {
            let d = hypot(p.x - cg.rect.minX, p.y - cg.rect.minY) + hypot(s.width - cg.rect.width, s.height - cg.rect.height)
            if d < bestDist { bestDist = d; best = w }
        }
    }
    return best
}

func matchingCGWindowID(for pid: pid_t, near pt: CGPoint?, exclude: Set<CGWindowID> = [], allowExisting: Bool = true) -> (id: CGWindowID, rect: CGRect)? {
    let all = cgWindows(for: pid)
    let fresh = all.filter { !exclude.contains($0.id) }
    let pool = !fresh.isEmpty ? fresh : (allowExisting ? all : [])
    guard !pool.isEmpty else { return nil }
    guard let pt else { return (pool[0].id, pool[0].rect) }
    let best = pool.min { a, b in
        hypot(a.rect.minX - pt.x, a.rect.minY - pt.y) < hypot(b.rect.minX - pt.x, b.rect.minY - pt.y)
    }!
    return (best.id, best.rect)
}

func checkBoldInAXTree(_ el: AXUIElement, depth: Int, maxDepth: Int) -> (foundTextArea: Bool, hasBold: Bool, boldChars: Int, totalChars: Int, sample: String) {
    if depth > maxDepth { return (false, false, 0, 0, "") }
    let role = axString(el, kAXRoleAttribute) ?? ""
    if role == "AXTextArea" {
        let fullText = axString(el, kAXValueAttribute) ?? ""
        let len = (fullText as NSString).length
        var boldChars = 0
        if len > 0 {
            var rng = CFRange(location: 0, length: len)
            if let rangeVal = AXValueCreate(.cfRange, &rng) {
                var attrObj: AnyObject?
                let err = AXUIElementCopyParameterizedAttributeValue(
                    el,
                    kAXAttributedStringForRangeParameterizedAttribute as CFString,
                    rangeVal,
                    &attrObj
                )
                if err == .success, let astr = attrObj as? NSAttributedString {
                    astr.enumerateAttributes(in: NSRange(location: 0, length: astr.length), options: []) { attrs, subRange, _ in
                        var isBold = false
                        if let font = attrs[.font] as? NSFont {
                            let traits = NSFontManager.shared.traits(of: font)
                            if traits.contains(.boldFontMask) || font.fontName.lowercased().contains("bold") {
                                isBold = true
                            }
                        } else if let axFont = attrs[NSAttributedString.Key("AXFont")] as? [String: Any] {
                            let fname = ((axFont["AXFontName"] as? String) ?? "") + " " + ((axFont["AXVisibleName"] as? String) ?? "")
                            if fname.lowercased().contains("bold") { isBold = true }
                        }
                        if isBold { boldChars += subRange.length }
                    }
                }
            }
        }
        let cleanSample = fullText.replacingOccurrences(of: "\n", with: "\\n").trimmingCharacters(in: .whitespacesAndNewlines)
        return (true, boldChars > 0, boldChars, len, String(cleanSample.prefix(160)))
    }
    if let children = axAttr(el, kAXChildrenAttribute) as? [AXUIElement] {
        for c in children {
            let r = checkBoldInAXTree(c, depth: depth + 1, maxDepth: maxDepth)
            if r.foundTextArea { return r }
        }
    }
    return (false, false, 0, 0, "")
}

func dumpAXTree(_ el: AXUIElement, depth: Int, maxDepth: Int, tailMode: Bool, lines: inout [String]) {
    if depth > maxDepth || lines.count >= 250 { return }
    let role = axString(el, kAXRoleAttribute) ?? ""
    let title = axString(el, kAXTitleAttribute) ?? ""
    let desc = axString(el, kAXDescriptionAttribute) ?? ""
    let valAny = axAttr(el, kAXValueAttribute)
    let valStr: String = {
        if let s = valAny as? String { return s }
        if let n = valAny as? NSNumber { return n.stringValue }
        return ""
    }()
    let interestingRoles: Set<String> = [
        "AXWindow", "AXStaticText", "AXTextArea", "AXTextField", "AXComboBox",
        "AXWebArea", "AXHeading", "AXLink", "AXCheckBox", "AXCell"
    ]
    let cleanVal = valStr.replacingOccurrences(of: "\n", with: "\\n").trimmingCharacters(in: .whitespacesAndNewlines)
    let cleanTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
    let cleanDesc = desc.trimmingCharacters(in: .whitespacesAndNewlines)
    if interestingRoles.contains(role) && (!cleanVal.isEmpty || !cleanTitle.isEmpty || !cleanDesc.isEmpty) {
        let preview: String
        if cleanVal.count > 260 {
            preview = tailMode ? ("..." + String(cleanVal.suffix(260))) : (String(cleanVal.prefix(260)) + "...")
        } else {
            preview = cleanVal
        }
        var parts = ["[\(role)]"]
        if !cleanTitle.isEmpty { parts.append("title=\"\(cleanTitle)\"") }
        if !cleanDesc.isEmpty && cleanDesc != cleanTitle { parts.append("desc=\"\(cleanDesc)\"") }
        if !preview.isEmpty { parts.append("val=\"\(preview)\"") }
        lines.append(parts.joined(separator: " "))
    }
    if let children = axAttr(el, kAXChildrenAttribute) as? [AXUIElement] {
        for c in children {
            dumpAXTree(c, depth: depth + 1, maxDepth: maxDepth, tailMode: tailMode, lines: &lines)
        }
    }
}

func pressCloseOrDismiss(_ win: AXUIElement, discardUnsaved: Bool) {
    if let btn = axAttr(win, kAXCloseButtonAttribute) {
        AXUIElementPerformAction(btn as! AXUIElement, kAXPressAction as CFString)
    }
    guard discardUnsaved else { return }
    usleep(200_000)
    // Only dismiss unsaved-document sheets ("Delete" / "Don't Save") when --discard-unsaved is explicitly requested!
    if let sheets = axAttr(win, "AXSheets") as? [AXUIElement], let sh = sheets.first {
        func findButton(_ el: AXUIElement, depth: Int) -> AXUIElement? {
            if depth > 6 { return nil }
            if axString(el, kAXRoleAttribute) == "AXButton" {
                let t = (axString(el, kAXTitleAttribute) ?? "").lowercased()
                if t == "delete" || t == "don't save" || t == "revert" || t == "close" { return el }
            }
            if let ch = axAttr(el, kAXChildrenAttribute) as? [AXUIElement] {
                for c in ch { if let b = findButton(c, depth: depth + 1) { return b } }
            }
            return nil
        }
        if let b = findButton(sh, depth: 0) {
            AXUIElementPerformAction(b, kAXPressAction as CFString)
        }
    }
}

guard !args.isEmpty else {
    fputs("Usage: flashcua_ax <open|move|read|close|monitor2> ...\n", stderr)
    exit(1)
}

if !AXIsProcessTrusted() {
    fputs("[flashcua_ax] ERROR: AXIsProcessTrusted() == false\n", stderr)
    exit(1)
}

let cmd = args[0]

switch cmd {
case "monitor2":
    // Convert AppKit NSScreen to global CG top-left coordinates!
    let screens = NSScreen.screens
    guard let primary = screens.first else {
        fputs("[flashcua_ax] ERROR: no active displays\n", stderr)
        exit(1)
    }
    let primaryH = primary.frame.height
    let target = screens.count > 1 ? screens[1] : primary
    let cgX = target.frame.minX
    let cgY = primaryH - target.frame.maxY
    print("\(Int(cgX)) \(Int(cgY)) \(Int(target.frame.width)) \(Int(target.frame.height))")

case "open":
    guard args.count >= 2 else { fputs("Usage: flashcua_ax open <AppName> [--arg <path-or-url>] [--x N --y N --w N --h N]\n", stderr); exit(1) }
    let appName = args[1]
    guard let url = appURL(named: appName) else {
        fputs("[flashcua_ax] App not found: \(appName)\n", stderr)
        exit(1)
    }
    let existingApp = runningApp(named: appName)
    let existingPID = existingApp?.processIdentifier
    let beforeWids: Set<CGWindowID> = existingPID.map { Set(cgWindows(for: $0).map { $0.id }) } ?? []
    let beforeAxCount = existingPID.map { axWindows(for: $0).count } ?? 0
    let bgMode = hasFlag("background")
    let prevFront = bgMode ? NSWorkspace.shared.frontmostApplication : nil

    let cfg = NSWorkspace.OpenConfiguration()
    cfg.activates = !bgMode
    cfg.createsNewApplicationInstance = hasFlag("new")

    let sem = DispatchSemaphore(value: 0)
    var launchedApp: NSRunningApplication?
    var openErr: Error?

    if let argStr = opt("arg") {
        let targetURL: URL
        if argStr.contains("://") {
            guard let parsed = URL(string: argStr) else {
                fputs("[flashcua_ax] ERROR: invalid URL argument: \(argStr)\n", stderr)
                exit(1)
            }
            targetURL = parsed
        } else {
            targetURL = URL(fileURLWithPath: argStr)
        }
        NSWorkspace.shared.open([targetURL], withApplicationAt: url, configuration: cfg) { app, err in
            launchedApp = app; openErr = err; sem.signal()
        }
    } else {
        NSWorkspace.shared.openApplication(at: url, configuration: cfg) { app, err in
            launchedApp = app; openErr = err; sem.signal()
        }
    }
    sem.wait()
    if let openErr {
        fputs("[flashcua_ax] Open failed: \(openErr)\n", stderr)
        exit(1)
    }

    guard let pid = launchedApp?.processIdentifier ?? runningApp(named: appName)?.processIdentifier else {
        fputs("[flashcua_ax] Could not resolve PID for \(appName)\n", stderr)
        exit(1)
    }

    // If app was already running without --arg and didn't spawn a new window, trigger Cmd+N strictly via
    // isolated privateState postToPid(pid) — NEVER .cghidEventTap (which would leak Cmd+N into user's frontmost app)!
    if hasFlag("new-window") {
        usleep(250_000)
        if axWindows(for: pid).count <= beforeAxCount {
            let src = CGEventSource(stateID: .privateState)
            if let act = NSEvent.otherEvent(with: .appKitDefined, location: .zero, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: 0, context: nil, subtype: 1, data1: 0, data2: 0)?.cgEvent {
                act.postToPid(pid); usleep(15_000)
            }
            if let kd = CGEvent(keyboardEventSource: src, virtualKey: 45, keyDown: true),
               let ku = CGEvent(keyboardEventSource: src, virtualKey: 45, keyDown: false) { // 'n' = 45
                kd.flags = .maskCommand; ku.flags = .maskCommand
                kd.postToPid(pid); usleep(12_000); ku.postToPid(pid)
            }
            if let deact = NSEvent.otherEvent(with: .appKitDefined, location: .zero, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: 0, context: nil, subtype: 2, data1: 0, data2: 0)?.cgEvent {
                usleep(15_000); deact.postToPid(pid)
            }
        }
    }

    // Wait for window to appear; refuse to silently hijack a pre-existing user window unless --reuse-existing
    // is passed (or app is single-window like Calculator / had 0 prior windows).
    let allowExisting = hasFlag("reuse-existing") || beforeWids.isEmpty || appName.lowercased() == "calculator"
    let waitMs = Int(opt("wait-ms") ?? "2500") ?? 2500
    var targetAx: AXUIElement?
    let t0 = Date()
    while Date().timeIntervalSince(t0) * 1000.0 < Double(waitMs) {
        let ws = axWindows(for: pid)
        if !ws.isEmpty && (beforeAxCount == 0 || ws.count > beforeAxCount || (allowExisting && Date().timeIntervalSince(t0) > 0.6)) {
            targetAx = ws.first
            break
        }
        usleep(50_000)
    }

    let xOpt = opt("x").flatMap(Double.init)
    let yOpt = opt("y").flatMap(Double.init)
    let wOpt = opt("w").flatMap(Double.init)
    let hOpt = opt("h").flatMap(Double.init)

    if let win = targetAx {
        // Set position -> size -> position (macOS AX best practice when crossing displays!)
        if let x = xOpt, let y = yOpt {
            setAxPoint(win, CGPoint(x: x, y: y))
            usleep(60_000)
        }
        if let w = wOpt, let h = hOpt {
            setAxSize(win, CGSize(width: w, height: h))
            usleep(60_000)
        }
        if let x = xOpt, let y = yOpt {
            setAxPoint(win, CGPoint(x: x, y: y))
            usleep(120_000)
        }
    }

    // Immediately restore user's frontmost app if macOS cold-launch self-activation grabbed focus in --background mode!
    if bgMode, let pf = prevFront, pf.processIdentifier != pid,
       NSWorkspace.shared.frontmostApplication?.processIdentifier != pf.processIdentifier {
        pf.activate(options: [])
    }

    let nearPt = (xOpt != nil && yOpt != nil) ? CGPoint(x: xOpt!, y: yOpt!) : nil
    if let matched = matchingCGWindowID(for: pid, near: nearPt, exclude: beforeWids, allowExisting: allowExisting) {
        print("id=\(matched.id) pid=\(pid) frame=(\(Int(matched.rect.minX)),\(Int(matched.rect.minY)) \(Int(matched.rect.width))x\(Int(matched.rect.height)))")
    } else {
        fputs("[flashcua_ax] ERROR: No fresh CGWindowID found for \(appName) (pid=\(pid)); pass --reuse-existing to target an existing window\n", stderr)
        exit(1)
    }

case "move":
    guard args.count >= 2, let app = runningApp(named: args[1]) else {
        fputs("Usage: flashcua_ax move <AppName> --x N --y N [--w N --h N] [--window-id N]\n", stderr)
        exit(1)
    }
    let pid = app.processIdentifier
    let wid = opt("window-id").flatMap { UInt32($0) }
    guard let win = matchAxWindow(for: pid, windowID: wid) else {
        fputs("[flashcua_ax] No AX window for \(args[1])\n", stderr)
        exit(1)
    }
    let xOpt = opt("x").flatMap(Double.init)
    let yOpt = opt("y").flatMap(Double.init)
    let wOpt = opt("w").flatMap(Double.init)
    let hOpt = opt("h").flatMap(Double.init)
    if let x = xOpt, let y = yOpt { setAxPoint(win, CGPoint(x: x, y: y)); usleep(60_000) }
    if let w = wOpt, let h = hOpt { setAxSize(win, CGSize(width: w, height: h)); usleep(60_000) }
    if let x = xOpt, let y = yOpt { setAxPoint(win, CGPoint(x: x, y: y)); usleep(100_000) }
    let nearPt = (xOpt != nil && yOpt != nil) ? CGPoint(x: xOpt!, y: yOpt!) : nil
    if let matched = matchingCGWindowID(for: pid, near: nearPt) {
        print("id=\(matched.id) pid=\(pid) frame=(\(Int(matched.rect.minX)),\(Int(matched.rect.minY)) \(Int(matched.rect.width))x\(Int(matched.rect.height)))")
    }

case "read":
    guard args.count >= 2, let app = runningApp(named: args[1]) else {
        fputs("Usage: flashcua_ax read <AppName> [--window-id N] [--max-depth N] [--tail] [--check-bold]\n", stderr)
        exit(1)
    }
    let pid = app.processIdentifier
    let wid = opt("window-id").flatMap { UInt32($0) }
    let maxDepth = Int(opt("max-depth") ?? "10") ?? 10
    let tailMode = hasFlag("tail")
    guard let win = matchAxWindow(for: pid, windowID: wid) else {
        fputs("[flashcua_ax] No matching AX window for \(args[1])\n", stderr)
        exit(1)
    }
    if hasFlag("check-bold") {
        let r = checkBoldInAXTree(win, depth: 0, maxDepth: maxDepth)
        print("[AXBold] found=\(r.foundTextArea) bold=\(r.hasBold) bold_chars=\(r.boldChars) total_chars=\(r.totalChars) text=\"\(r.sample)\"")
        exit(0)
    }
    if let doc = axString(win, kAXDocumentAttribute), !doc.isEmpty {
        print("[AXDocument] \(doc)")
    }
    var lines: [String] = []
    dumpAXTree(win, depth: 0, maxDepth: maxDepth, tailMode: tailMode, lines: &lines)
    for l in lines { print(l) }

case "close":
    guard args.count >= 2, let app = runningApp(named: args[1]) else { exit(0) }
    if hasFlag("quit") {
        app.terminate()
        exit(0)
    }
    let wid = opt("window-id").flatMap { UInt32($0) }
    if let win = matchAxWindow(for: app.processIdentifier, windowID: wid) {
        pressCloseOrDismiss(win, discardUnsaved: hasFlag("discard-unsaved"))
    }

default:
    fputs("[flashcua_ax] Unknown command: \(cmd)\n", stderr)
    exit(1)
}
