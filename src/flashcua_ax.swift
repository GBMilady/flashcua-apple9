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
    return (axAttr(appEl, kAXWindowsAttribute) as? [AXUIElement]) ?? []
}

func matchAxWindow(for pid: pid_t, windowID: CGWindowID?) -> AXUIElement? {
    let wins = axWindows(for: pid)
    guard !wins.isEmpty else { return nil }
    guard let wid = windowID,
          let cg = cgWindows(for: pid).first(where: { $0.id == wid }) else {
        return wins.first
    }
    var best: AXUIElement? = wins.first
    var bestDist = Double.greatestFiniteMagnitude
    for w in wins {
        if let p = axPoint(w, kAXPositionAttribute), let s = axSize(w, kAXSizeAttribute) {
            let d = hypot(p.x - cg.rect.minX, p.y - cg.rect.minY) + hypot(s.width - cg.rect.width, s.height - cg.rect.height)
            if d < bestDist { bestDist = d; best = w }
        }
    }
    return best
}

func matchingCGWindowID(for pid: pid_t, near pt: CGPoint?, exclude: Set<CGWindowID> = []) -> (id: CGWindowID, rect: CGRect)? {
    let all = cgWindows(for: pid)
    let fresh = all.filter { !exclude.contains($0.id) }
    let pool = fresh.isEmpty ? all : fresh
    guard !pool.isEmpty else { return nil }
    guard let pt else { return (pool[0].id, pool[0].rect) }
    let best = pool.min { a, b in
        hypot(a.rect.minX - pt.x, a.rect.minY - pt.y) < hypot(b.rect.minX - pt.x, b.rect.minY - pt.y)
    }!
    return (best.id, best.rect)
}

func dumpAXTree(_ el: AXUIElement, depth: Int, maxDepth: Int, lines: inout [String]) {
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
        let preview = cleanVal.count > 240 ? String(cleanVal.prefix(240)) + "..." : cleanVal
        var parts = ["[\(role)]"]
        if !cleanTitle.isEmpty { parts.append("title=\"\(cleanTitle)\"") }
        if !cleanDesc.isEmpty && cleanDesc != cleanTitle { parts.append("desc=\"\(cleanDesc)\"") }
        if !preview.isEmpty { parts.append("val=\"\(preview)\"") }
        lines.append(parts.joined(separator: " "))
    }
    if let children = axAttr(el, kAXChildrenAttribute) as? [AXUIElement] {
        for c in children {
            dumpAXTree(c, depth: depth + 1, maxDepth: maxDepth, lines: &lines)
        }
    }
}

func pressCloseOrDismiss(_ win: AXUIElement) {
    if let btn = axAttr(win, kAXCloseButtonAttribute) {
        AXUIElementPerformAction(btn as! AXUIElement, kAXPressAction as CFString)
    }
    usleep(200_000)
    // If an unsaved-document sheet appears ("Delete" / "Don't Save"), dismiss it via AX cleanly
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
    let primaryH = screens[0].frame.height
    let target = screens.count > 1 ? screens[1] : screens[0]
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

    let cfg = NSWorkspace.OpenConfiguration()
    cfg.activates = true
    cfg.createsNewApplicationInstance = hasFlag("new")

    let sem = DispatchSemaphore(value: 0)
    var launchedApp: NSRunningApplication?
    var openErr: Error?

    if let argStr = opt("arg") {
        let targetURL: URL = argStr.contains("://") ? URL(string: argStr)! : URL(fileURLWithPath: argStr)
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

    // If app was already running without --arg and didn't spawn a new window, trigger Cmd+N cleanly via PID if --new-window is set
    if hasFlag("new-window") {
        usleep(250_000)
        if axWindows(for: pid).count <= beforeAxCount {
            let src = CGEventSource(stateID: .hidSystemState)
            if let kd = CGEvent(keyboardEventSource: src, virtualKey: 45, keyDown: true),
               let ku = CGEvent(keyboardEventSource: src, virtualKey: 45, keyDown: false) { // 'n' = 45
                kd.flags = .maskCommand; ku.flags = .maskCommand
                kd.post(tap: .cghidEventTap); usleep(10_000); ku.post(tap: .cghidEventTap)
            }
        }
    }

    // Wait for window to appear
    let waitMs = Int(opt("wait-ms") ?? "2500") ?? 2500
    var targetAx: AXUIElement?
    let t0 = Date()
    while Date().timeIntervalSince(t0) * 1000.0 < Double(waitMs) {
        let ws = axWindows(for: pid)
        if !ws.isEmpty && (beforeAxCount == 0 || ws.count > beforeAxCount || Date().timeIntervalSince(t0) > 0.6) {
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

    let nearPt = (xOpt != nil && yOpt != nil) ? CGPoint(x: xOpt!, y: yOpt!) : nil
    if let matched = matchingCGWindowID(for: pid, near: nearPt, exclude: beforeWids) {
        print("id=\(matched.id) pid=\(pid) frame=(\(Int(matched.rect.minX)),\(Int(matched.rect.minY)) \(Int(matched.rect.width))x\(Int(matched.rect.height)))")
    } else {
        fputs("[flashcua_ax] WARN: No matching CGWindowID found for pid=\(pid)\n", stderr)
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
        fputs("Usage: flashcua_ax read <AppName> [--window-id N] [--max-depth N]\n", stderr)
        exit(1)
    }
    let pid = app.processIdentifier
    let wid = opt("window-id").flatMap { UInt32($0) }
    let maxDepth = Int(opt("max-depth") ?? "10") ?? 10
    guard let win = matchAxWindow(for: pid, windowID: wid) else {
        fputs("[flashcua_ax] No AX window for \(args[1])\n", stderr)
        exit(1)
    }
    if let doc = axString(win, kAXDocumentAttribute), !doc.isEmpty {
        print("[AXDocument] \(doc)")
    }
    var lines: [String] = []
    dumpAXTree(win, depth: 0, maxDepth: maxDepth, lines: &lines)
    for l in lines { print(l) }

case "close":
    guard args.count >= 2, let app = runningApp(named: args[1]) else { exit(0) }
    if hasFlag("quit") {
        app.terminate()
        exit(0)
    }
    let wid = opt("window-id").flatMap { UInt32($0) }
    if let win = matchAxWindow(for: app.processIdentifier, windowID: wid) {
        pressCloseOrDismiss(win)
    }

default:
    fputs("[flashcua_ax] Unknown command: \(cmd)\n", stderr)
    exit(1)
}
