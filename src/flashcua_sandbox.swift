// flashcua_sandbox.swift — Native AppKit Multi-Widget Verification Sandbox on Monitor #2
//
// Opens a clean, non-floating AppKit window on NSScreen.screens[1] (Monitor #2) so FlashCUA-Apple9's
// live desktop controller (bin/flashcua_desktop) can be verified end-to-end across real macOS controls:
//   1. NSTextField ("Message")
//   2. NSButton checkbox ("Confirm live handoff")
//   3. NSButton ("Submit")
//   4. Visual green confirmation state ("VERIFIED: <text>") + stdout telemetry.

import AppKit
import Foundation

final class SandboxController: NSObject, NSWindowDelegate {
    let window: NSWindow
    let textField: NSTextField
    let checkbox: NSButton
    let submitButton: NSButton
    let statusLabel: NSTextField
    let bannerBox: NSBox

    init(background: Bool) {
        let screens = NSScreen.screens
        guard let fallbackScreen = screens.first else {
            fputs("[sandbox] ERROR: no screens available\n", stderr)
            exit(1)
        }
        let targetScreen = screens.count > 1 ? screens[1] : fallbackScreen
        let screen = targetScreen.visibleFrame
        let w: CGFloat = 720
        let h: CGFloat = 440
        let rect = CGRect(
            x: screen.minX + max(20, (screen.width - w) / 2),
            y: screen.minY + max(20, (screen.height - h) / 2),
            width: w,
            height: h
        )

        if background {
            let panel = NSPanel(
                contentRect: CGRect(x: 0, y: 0, width: w, height: h),
                styleMask: [.titled, .closable, .nonactivatingPanel],
                backing: .buffered,
                defer: false,
                screen: targetScreen
            )
            panel.becomesKeyOnlyIfNeeded = true
            panel.hidesOnDeactivate = false
            window = panel
        } else {
            window = NSWindow(
                contentRect: CGRect(x: 0, y: 0, width: w, height: h),
                styleMask: [.titled, .closable, .miniaturizable],
                backing: .buffered,
                defer: false,
                screen: targetScreen
            )
        }
        window.setFrameOrigin(rect.origin)
        window.title = "FlashCUA Desktop Sandbox"
        window.level = .normal
        window.backgroundColor = NSColor(calibratedWhite: 0.11, alpha: 1.0)

        let root = NSView(frame: CGRect(x: 0, y: 0, width: w, height: h))
        window.contentView = root

        let header = NSTextField(labelWithString: "FlashCUA Desktop Sandbox")
        header.font = NSFont.systemFont(ofSize: 26, weight: .bold)
        header.textColor = .white
        header.frame = CGRect(x: 40, y: 365, width: 640, height: 36)
        root.addSubview(header)

        let fieldLabel = NSTextField(labelWithString: "Message:")
        fieldLabel.font = NSFont.systemFont(ofSize: 18, weight: .semibold)
        fieldLabel.textColor = NSColor(calibratedWhite: 0.88, alpha: 1.0)
        fieldLabel.frame = CGRect(x: 40, y: 300, width: 200, height: 26)
        root.addSubview(fieldLabel)

        textField = NSTextField(frame: CGRect(x: 40, y: 245, width: 640, height: 44))
        textField.font = NSFont.monospacedSystemFont(ofSize: 20, weight: .medium)
        textField.placeholderString = "Click here and type message"
        textField.bezelStyle = .roundedBezel
        textField.focusRingType = .exterior
        root.addSubview(textField)

        checkbox = NSButton(checkboxWithTitle: "Confirm live handoff", target: nil, action: nil)
        checkbox.font = NSFont.systemFont(ofSize: 20, weight: .medium)
        checkbox.attributedTitle = NSAttributedString(
            string: " Confirm live handoff",
            attributes: [.foregroundColor: NSColor.white, .font: NSFont.systemFont(ofSize: 20, weight: .medium)]
        )
        checkbox.frame = CGRect(x: 40, y: 175, width: 340, height: 36)
        root.addSubview(checkbox)

        submitButton = NSButton(title: "Submit", target: nil, action: nil)
        submitButton.bezelStyle = .rounded
        submitButton.font = NSFont.systemFont(ofSize: 20, weight: .bold)
        submitButton.frame = CGRect(x: 40, y: 100, width: 200, height: 50)
        root.addSubview(submitButton)

        bannerBox = NSBox(frame: CGRect(x: 40, y: 28, width: 640, height: 52))
        bannerBox.boxType = .custom
        bannerBox.cornerRadius = 8
        bannerBox.borderWidth = 1
        bannerBox.borderColor = NSColor(calibratedWhite: 0.30, alpha: 1.0)
        bannerBox.fillColor = NSColor(calibratedWhite: 0.17, alpha: 1.0)
        root.addSubview(bannerBox)

        statusLabel = NSTextField(labelWithString: "STATUS: WAITING FOR INPUT")
        statusLabel.font = NSFont.monospacedSystemFont(ofSize: 18, weight: .bold)
        statusLabel.textColor = NSColor(calibratedRed: 0.95, green: 0.78, blue: 0.35, alpha: 1.0)
        statusLabel.frame = CGRect(x: 16, y: 12, width: 608, height: 28)
        bannerBox.contentView?.addSubview(statusLabel)

        super.init()
        window.delegate = self
        submitButton.target = self
        submitButton.action = #selector(onSubmit)
        checkbox.target = self
        checkbox.action = #selector(onCheckbox)
    }

    @objc func onCheckbox() {
        let state = checkbox.state == .on ? "CHECKED" : "UNCHECKED"
        print("[sandbox] checkbox=\(state)")
        fflush(stdout)
    }

    @objc func onSubmit() {
        let msg = textField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        let ok = (checkbox.state == .on) && !msg.isEmpty
        if ok {
            statusLabel.stringValue = "DONE — VERIFIED: \(msg)"
            statusLabel.textColor = NSColor(calibratedRed: 0.32, green: 0.95, blue: 0.55, alpha: 1.0)
            bannerBox.fillColor = NSColor(calibratedRed: 0.08, green: 0.28, blue: 0.14, alpha: 1.0)
            bannerBox.borderColor = NSColor(calibratedRed: 0.25, green: 0.85, blue: 0.45, alpha: 1.0)
            print("[sandbox] SUBMITTED OK msg=\"\(msg)\" checked=true")
        } else {
            statusLabel.stringValue = "INCOMPLETE: msg=\"\(msg)\" checked=\(checkbox.state == .on)"
            statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.45, blue: 0.40, alpha: 1.0)
            bannerBox.fillColor = NSColor(calibratedRed: 0.28, green: 0.10, blue: 0.10, alpha: 1.0)
            print("[sandbox] SUBMITTED INCOMPLETE msg=\"\(msg)\" checked=\(checkbox.state == .on)")
        }
        fflush(stdout)
    }

    func show(background: Bool) {
        if !background {
            NSApp.activate(ignoringOtherApps: true)
            window.makeKeyAndOrderFront(nil)
        }
        window.orderFrontRegardless()
        print("[sandbox] READY windowID=\(window.windowNumber) frame=(\(Int(window.frame.minX)),\(Int(window.frame.minY)) \(Int(window.frame.width))x\(Int(window.frame.height)))")
        fflush(stdout)
    }

    func windowWillClose(_ notification: Notification) {
        NSApp.terminate(nil)
    }
}

setvbuf(stdout, nil, _IOLBF, 0)
let app = NSApplication.shared
let bgMode = CommandLine.arguments.contains("--background")
app.setActivationPolicy(bgMode ? .accessory : .regular)
let ctrl = SandboxController(background: bgMode)
ctrl.show(background: bgMode)
app.run()
