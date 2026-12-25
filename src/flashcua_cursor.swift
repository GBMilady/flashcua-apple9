// flashcua_cursor.swift — Zero-Interference Virtual Second Cursor (Glowing Fairy Orb + Stardust Trail)
//
// Renders a hardware-composited 60 FPS CoreAnimation overlay on the target display so the user can
// watch Nei-chan's autonomous mouse/keyboard/zoom actions live WITHOUT touching the user's real cursor
// or stealing focus.
//
// CRITICAL: Sets window.sharingType = .none so the fairy orb is 100% visible to human eyes while
// 100% INVISIBLE to ScreenCaptureKit — zero Sparse-RLT / GPU Row-Ckpt / IosaColorManager interference!

import AppKit
import CoreGraphics
import Foundation
import QuartzCore

final class FairyCursorOverlay {
    enum ClickStyle {
        case left
        case doubleClick
        case right
    }

    static let shared = FairyCursorOverlay()

    private var window: NSWindow?
    private var rootLayer: CALayer?
    private var trailLayer: CAShapeLayer?
    private var trailGlowLayer: CAShapeLayer?
    private var emitterLayer: CAEmitterLayer?
    private var orbContainer: CALayer?
    private var orbAura: CALayer?
    private var orbCore: CALayer?
    private var zoomBoxLayer: CAShapeLayer?

    private var screenFrame: CGRect = .zero
    private var primaryH: CGFloat = 1080.0
    private var currentLocalPt: CGPoint = .zero
    private var hasPosition = false
    private var trailPoints: [(pt: CGPoint, t: CFTimeInterval)] = []
    private var displayTimer: DispatchSourceTimer?
    private var animStartPt: CGPoint = .zero
    private var animEndPt: CGPoint = .zero
    private var animStartTime: CFTimeInterval = 0
    private var animDuration: CFTimeInterval = 0
    private var enabled = false

    private init() {}

    private func runOnMain(_ block: @escaping () -> Void) {
        if Thread.isMainThread { block() } else { DispatchQueue.main.async(execute: block) }
    }

    private func cgPointToLocal(_ cgPt: CGPoint) -> CGPoint {
        let appKitX = cgPt.x
        let appKitY = primaryH - cgPt.y
        return CGPoint(x: appKitX - screenFrame.minX, y: appKitY - screenFrame.minY)
    }

    private func cgRectToLocal(_ cgRect: CGRect) -> CGRect {
        let appKitY = primaryH - cgRect.maxY
        return CGRect(
            x: cgRect.minX - screenFrame.minX,
            y: appKitY - screenFrame.minY,
            width: cgRect.width,
            height: cgRect.height
        )
    }

    private func makeSoftCircleImage(diameter: CGFloat, innerColor: NSColor, midColor: NSColor, outerColor: NSColor) -> CGImage? {
        let sz = Int(diameter * 2)
        let cs = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil, width: sz, height: sz, bitsPerComponent: 8, bytesPerRow: sz * 4,
            space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        let colors = [innerColor.cgColor, midColor.cgColor, outerColor.cgColor] as CFArray
        let locs: [CGFloat] = [0.0, 0.42, 1.0]
        guard let grad = CGGradient(colorsSpace: cs, colors: colors, locations: locs) else { return nil }
        let c = CGPoint(x: CGFloat(sz) * 0.5, y: CGFloat(sz) * 0.5)
        ctx.drawRadialGradient(grad, startCenter: c, startRadius: 0, endCenter: c, endRadius: CGFloat(sz) * 0.5, options: [])
        return ctx.makeImage()
    }

    func start(forCGRect cgArea: CGRect) {
        runOnMain { [weak self] in
            guard let self else { return }
            let screens = NSScreen.screens
            guard let primary = screens.first else { return }
            self.primaryH = primary.frame.height

            // Find the NSScreen containing the center of cgArea
            let centerAK = CGPoint(x: cgArea.midX, y: self.primaryH - cgArea.midY)
            let targetScreen = screens.first(where: { $0.frame.contains(centerAK) })
                ?? (screens.count > 1 ? screens[1] : primary)
            self.screenFrame = targetScreen.frame

            if let old = self.window { old.orderOut(nil) }

            let win = NSWindow(
                contentRect: targetScreen.frame,
                styleMask: [.borderless],
                backing: .buffered,
                defer: false,
                screen: targetScreen
            )
            win.setFrame(targetScreen.frame, display: false)
            win.isOpaque = false
            win.backgroundColor = .clear
            win.hasShadow = false
            win.ignoresMouseEvents = true
            win.level = .screenSaver
            win.collectionBehavior = [.canJoinAllSpaces, .stationary, .ignoresCycle, .fullScreenAuxiliary]
            // CRITICAL: Invisible to ScreenCaptureKit / CGWindowListCreateImage so VLM & Sparse-RLT stay 100% clean!
            win.sharingType = .none

            let view = NSView(frame: CGRect(origin: .zero, size: targetScreen.frame.size))
            view.wantsLayer = true
            let root = CALayer()
            root.frame = view.bounds
            root.backgroundColor = CGColor.clear
            view.layer = root
            win.contentView = view

            // 1. Soft outer glow trail ribbon
            let tGlow = CAShapeLayer()
            tGlow.frame = root.bounds
            tGlow.fillColor = nil
            tGlow.strokeColor = NSColor(calibratedRed: 0.45, green: 0.88, blue: 1.0, alpha: 0.34).cgColor
            tGlow.lineWidth = 7.5
            tGlow.lineCap = .round
            tGlow.lineJoin = .round
            root.addSublayer(tGlow)

            // 2. Crisp starlight inner trail filament
            let tLine = CAShapeLayer()
            tLine.frame = root.bounds
            tLine.fillColor = nil
            tLine.strokeColor = NSColor(calibratedRed: 0.88, green: 0.96, blue: 1.0, alpha: 0.78).cgColor
            tLine.lineWidth = 2.4
            tLine.lineCap = .round
            tLine.lineJoin = .round
            root.addSublayer(tLine)

            // 3. Ethereal stardust particle emitter behind the orb
            let emitter = CAEmitterLayer()
            emitter.frame = root.bounds
            emitter.emitterShape = .point
            emitter.renderMode = .additive
            emitter.birthRate = 0.0 // Active while gliding / clicking

            let mote = CAEmitterCell()
            mote.contents = self.makeSoftCircleImage(
                diameter: 10,
                innerColor: NSColor(calibratedRed: 1.0, green: 0.98, blue: 1.0, alpha: 0.95),
                midColor: NSColor(calibratedRed: 0.55, green: 0.88, blue: 1.0, alpha: 0.55),
                outerColor: NSColor(calibratedRed: 0.78, green: 0.50, blue: 1.0, alpha: 0.0)
            )
            mote.birthRate = 28
            mote.lifetime = 0.55
            mote.lifetimeRange = 0.22
            mote.velocity = 14
            mote.velocityRange = 18
            mote.emissionRange = .pi * 2
            mote.scale = 0.45
            mote.scaleRange = 0.25
            mote.scaleSpeed = -0.65
            mote.alphaSpeed = -1.65
            mote.color = NSColor(calibratedRed: 0.72, green: 0.92, blue: 1.0, alpha: 0.90).cgColor
            emitter.emitterCells = [mote]
            root.addSublayer(emitter)

            // 4. Translucent glowing viewfinder box for MSR_ASE_CORE foveated «zoom!...»
            let zBox = CAShapeLayer()
            zBox.frame = root.bounds
            zBox.fillColor = NSColor(calibratedRed: 0.35, green: 0.85, blue: 1.0, alpha: 0.06).cgColor
            zBox.strokeColor = NSColor(calibratedRed: 0.48, green: 0.92, blue: 1.0, alpha: 0.82).cgColor
            zBox.lineWidth = 2.0
            zBox.lineDashPattern = [8, 5]
            zBox.isHidden = true
            root.addSublayer(zBox)

            // 5. Glowing Fairy Orb (pearlescent core + cyan-lavender aura + gentle breathing pulse)
            let container = CALayer()
            container.bounds = CGRect(x: 0, y: 0, width: 44, height: 44)
            container.opacity = 0.0

            let aura = CALayer()
            aura.frame = container.bounds
            aura.contents = self.makeSoftCircleImage(
                diameter: 44,
                innerColor: NSColor(calibratedRed: 0.62, green: 0.94, blue: 1.0, alpha: 0.72),
                midColor: NSColor(calibratedRed: 0.75, green: 0.52, blue: 1.0, alpha: 0.34),
                outerColor: NSColor(calibratedRed: 0.55, green: 0.35, blue: 1.0, alpha: 0.0)
            )
            container.addSublayer(aura)

            let core = CALayer()
            core.frame = CGRect(x: 15, y: 15, width: 14, height: 14)
            core.contents = self.makeSoftCircleImage(
                diameter: 14,
                innerColor: NSColor(calibratedRed: 1.0, green: 1.0, blue: 1.0, alpha: 1.0),
                midColor: NSColor(calibratedRed: 0.78, green: 0.97, blue: 1.0, alpha: 0.92),
                outerColor: NSColor(calibratedRed: 0.50, green: 0.88, blue: 1.0, alpha: 0.0)
            )
            container.addSublayer(core)

            // Keep orb crisp & static when idle (0% WindowServer G15S Metal preemption during VLM inference!);
            // timer & stardust emitter wake dynamically ONLY during active glides/clicks/drags!
            root.addSublayer(container)

            self.window = win
            self.rootLayer = root
            self.trailGlowLayer = tGlow
            self.trailLayer = tLine
            self.emitterLayer = emitter
            self.orbContainer = container
            self.orbAura = aura
            self.orbCore = core
            self.zoomBoxLayer = zBox
            self.enabled = true

            // Seed orb gently at center of target area
            let initPt = self.cgPointToLocal(CGPoint(x: cgArea.midX, y: cgArea.midY))
            self.currentLocalPt = initPt
            self.animStartPt = initPt
            self.animEndPt = initPt
            self.hasPosition = true
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            container.position = initPt
            container.opacity = 0.95
            emitter.emitterPosition = initPt
            CATransaction.commit()

            win.orderFrontRegardless()
        }
    }

    private func wakeRenderLoop() {
        guard enabled, displayTimer == nil else { return }
        let t = DispatchSource.makeTimerSource(queue: .main)
        t.schedule(deadline: .now(), repeating: .milliseconds(16)) // 60 Hz strictly while animating
        t.setEventHandler { [weak self] in
            self?.tick()
        }
        t.resume()
        displayTimer = t
    }

    private func sleepRenderLoop() {
        displayTimer?.cancel()
        displayTimer = nil
    }

    private func tick() {
        guard enabled, let orb = orbContainer, let emitter = emitterLayer else {
            sleepRenderLoop()
            return
        }
        let now = CACurrentMediaTime()
        var moving = false
        if animDuration > 0 && now < animStartTime + animDuration {
            let u = min(1.0, max(0.0, (now - animStartTime) / animDuration))
            // Smooth cubic ease-out with subtle fairy-arc lift
            let ease = 1.0 - pow(1.0 - u, 3.0)
            let dx = animEndPt.x - animStartPt.x
            let dy = animEndPt.y - animStartPt.y
            let dist = hypot(dx, dy)
            let arcLift = min(22.0, dist * 0.08) * sin(u * .pi)
            let nx = animStartPt.x + dx * ease
            let ny = animStartPt.y + dy * ease + arcLift
            currentLocalPt = CGPoint(x: nx, y: ny)
            trailPoints.append((currentLocalPt, now))
            moving = true
        } else if animDuration > 0 {
            currentLocalPt = animEndPt
            animDuration = 0
            trailPoints.append((currentLocalPt, now))
        }

        // Prune trail points older than 0.34 s for a sleek fading comet tail
        let cutoff = now - 0.34
        while let first = trailPoints.first, first.t < cutoff {
            trailPoints.removeFirst()
        }
        if trailPoints.count > 26 {
            trailPoints.removeFirst(trailPoints.count - 26)
        }

        CATransaction.begin()
        CATransaction.setDisableActions(true)
        orb.position = currentLocalPt
        emitter.emitterPosition = currentLocalPt
        emitter.birthRate = moving ? 1.0 : 0.0

        if trailPoints.count >= 2 {
            let path = CGMutablePath()
            path.move(to: trailPoints[0].pt)
            for i in 1..<trailPoints.count {
                path.addLine(to: trailPoints[i].pt)
            }
            trailLayer?.path = path
            trailGlowLayer?.path = path
            let freshness = Float(min(1.0, max(0.0, (trailPoints.last!.t - cutoff) / 0.34)))
            trailLayer?.opacity = freshness
            trailGlowLayer?.opacity = freshness * 0.85
        } else {
            trailLayer?.path = nil
            trailGlowLayer?.path = nil
        }
        CATransaction.commit()

        // Sleep the 60 Hz timer as soon as glide + trail finish -> 0% GPU preemption during VLM inference!
        if !moving && trailPoints.count < 2 {
            trailPoints.removeAll()
            sleepRenderLoop()
        }
    }

    func moveTo(_ cgPoint: CGPoint, duration: Double = 0.16) {
        runOnMain { [weak self] in
            guard let self, self.enabled else { return }
            let dst = self.cgPointToLocal(cgPoint)
            self.animStartPt = self.hasPosition ? self.currentLocalPt : dst
            self.animEndPt = dst
            self.animStartTime = CACurrentMediaTime()
            self.animDuration = max(0.02, duration)
            self.hasPosition = true
            self.wakeRenderLoop()
        }
    }

    func clickBurst(at cgPoint: CGPoint, style: ClickStyle = .left) {
        runOnMain { [weak self] in
            guard let self, self.enabled, let root = self.rootLayer else { return }
            let pt = self.cgPointToLocal(cgPoint)
            self.animStartPt = self.hasPosition ? self.currentLocalPt : pt
            self.animEndPt = pt
            self.animStartTime = CACurrentMediaTime()
            self.animDuration = 0.11
            self.hasPosition = true
            self.wakeRenderLoop()

            let ringColor: CGColor = {
                switch style {
                case .left:        return NSColor(calibratedRed: 0.45, green: 0.94, blue: 1.0, alpha: 0.95).cgColor
                case .doubleClick: return NSColor(calibratedRed: 0.72, green: 0.82, blue: 1.0, alpha: 0.98).cgColor
                case .right:       return NSColor(calibratedRed: 1.0, green: 0.56, blue: 0.88, alpha: 0.95).cgColor
                }
            }()

            let rings = (style == .doubleClick) ? 2 : 1
            for idx in 0..<rings {
                let ring = CAShapeLayer()
                let r: CGFloat = 18
                ring.bounds = CGRect(x: 0, y: 0, width: r * 2, height: r * 2)
                ring.position = pt
                ring.path = CGPath(ellipseIn: ring.bounds, transform: nil)
                ring.fillColor = nil
                ring.strokeColor = ringColor
                ring.lineWidth = 2.4
                ring.opacity = 0.0
                root.addSublayer(ring)

                let delay = Double(idx) * 0.08
                let scale = CABasicAnimation(keyPath: "transform.scale")
                scale.fromValue = 0.25
                scale.toValue = 2.15
                scale.duration = 0.36

                let fade = CAKeyframeAnimation(keyPath: "opacity")
                fade.values = [0.95, 0.55, 0.0]
                fade.keyTimes = [0.0, 0.45, 1.0]
                fade.duration = 0.36

                let grp = CAAnimationGroup()
                grp.animations = [scale, fade]
                grp.duration = 0.36
                grp.beginTime = CACurrentMediaTime() + delay
                grp.timingFunction = CAMediaTimingFunction(name: .easeOut)
                grp.isRemovedOnCompletion = true
                ring.add(grp, forKey: "ripple")

                DispatchQueue.main.asyncAfter(deadline: .now() + 0.42 + delay) {
                    ring.removeFromSuperlayer()
                }
            }
        }
    }

    func typingPulse(at cgPoint: CGPoint) {
        runOnMain { [weak self] in
            guard let self, self.enabled, let root = self.rootLayer else { return }
            let pt = self.cgPointToLocal(cgPoint)
            let ring = CAShapeLayer()
            ring.bounds = CGRect(x: 0, y: 0, width: 28, height: 28)
            ring.position = pt
            ring.path = CGPath(ellipseIn: ring.bounds, transform: nil)
            ring.fillColor = nil
            ring.strokeColor = NSColor(calibratedRed: 0.85, green: 0.72, blue: 1.0, alpha: 0.85).cgColor
            ring.lineWidth = 1.8
            ring.opacity = 0.0
            root.addSublayer(ring)

            let scale = CABasicAnimation(keyPath: "transform.scale")
            scale.fromValue = 0.65; scale.toValue = 1.45; scale.duration = 0.28
            let fade = CAKeyframeAnimation(keyPath: "opacity")
            fade.values = [0.85, 0.0]; fade.duration = 0.28
            let grp = CAAnimationGroup()
            grp.animations = [scale, fade]; grp.duration = 0.28
            ring.add(grp, forKey: "typePulse")
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.32) { ring.removeFromSuperlayer() }
        }
    }

    func dragArc(from p0: CGPoint, to p1: CGPoint) {
        runOnMain { [weak self] in
            guard let self, self.enabled else { return }
            self.currentLocalPt = self.cgPointToLocal(p0)
            self.hasPosition = true
            self.animStartPt = self.currentLocalPt
            self.animEndPt = self.cgPointToLocal(p1)
            self.animStartTime = CACurrentMediaTime()
            self.animDuration = 0.26
            self.wakeRenderLoop()
        }
    }

    func showZoomBox(_ cgRect: CGRect?) {
        runOnMain { [weak self] in
            guard let self, self.enabled, let zBox = self.zoomBoxLayer else { return }
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            if let r = cgRect {
                let lr = self.cgRectToLocal(r)
                zBox.path = CGPath(roundedRect: lr, cornerWidth: 6, cornerHeight: 6, transform: nil)
                zBox.isHidden = false
            } else {
                zBox.path = nil
                zBox.isHidden = true
            }
            CATransaction.commit()
        }
    }

    func stop() {
        let cleanup = { [weak self] in
            guard let self else { return }
            self.enabled = false
            self.displayTimer?.cancel()
            self.displayTimer = nil
            self.window?.orderOut(nil)
            self.window = nil
        }
        if Thread.isMainThread { cleanup() } else { DispatchQueue.main.sync(execute: cleanup) }
    }
}
