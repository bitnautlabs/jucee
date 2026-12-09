import AppKit

enum ThunderboltSetupPrompt {
    private(set) static var showing: NSPanel?

    static func show(icon: NSImage?, answer: @escaping (Bool) -> Void) {
        if let showing {
            showing.orderFrontRegardless()
            showing.makeKeyAndOrderFront(nil)
            NSApp.activate()
            return
        }
        let width: CGFloat = 300
        let panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: width, height: 10),
                            styleMask: [.titled, .fullSizeContentView],
                            backing: .buffered, defer: false)
        panel.hidesOnDeactivate = false
        panel.titlebarAppearsTransparent = true
        panel.titleVisibility = .hidden
        panel.isMovableByWindowBackground = true
        panel.isFloatingPanel = true
        panel.level = .modalPanel
        for kind: NSWindow.ButtonType in [.closeButton, .miniaturizeButton, .zoomButton] {
            panel.standardWindowButton(kind)?.isHidden = true
        }

        let background = NSVisualEffectView()
        background.material = .popover
        background.blendingMode = .behindWindow
        background.state = .active

        let image = NSImageView()
        image.image = icon
        image.imageScaling = .scaleProportionallyUpOrDown
        image.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            image.widthAnchor.constraint(equalToConstant: 72),
            image.heightAnchor.constraint(equalToConstant: 72),
        ])

        let title = NSTextField(labelWithString: "Connect Macs over Thunderbolt")
        title.font = .systemFont(ofSize: 15, weight: .semibold)
        title.alignment = .center
        let subtitle = NSTextField(labelWithString: "Lets your Macs share one model.")
        subtitle.font = .systemFont(ofSize: NSFont.systemFontSize)
        subtitle.textColor = .secondaryLabelColor
        subtitle.alignment = .center

        let rows = NSStackView(views: [
            row("cable.connector", "Each Thunderbolt port gets its own address"),
            row("circle.slash", "Thunderbolt Bridge turns off"),
            row("wifi", "Wi‑Fi and Ethernet stay as they are"),
        ])
        rows.orientation = .vertical
        rows.alignment = .leading
        rows.spacing = 8

        let note = NSTextField(labelWithString: "Asks for your password once.")
        note.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        note.textColor = .secondaryLabelColor
        note.alignment = .center

        let close = { (setUp: Bool) in
            showing?.orderOut(nil)
            showing = nil
            answer(setUp)
        }
        let notNow = button("Not Now", key: "\u{1b}") { close(false) }
        let setUp = button("Set Up", key: "\r") { close(true) }
        let buttons = NSStackView(views: [notNow, setUp])
        buttons.orientation = .horizontal
        buttons.distribution = .fillEqually
        buttons.spacing = 10
        buttons.translatesAutoresizingMaskIntoConstraints = false

        let stack = NSStackView(views: [image, title, subtitle, rows, note, buttons])
        stack.orientation = .vertical
        stack.alignment = .centerX
        stack.spacing = 6
        stack.setCustomSpacing(14, after: image)
        stack.setCustomSpacing(18, after: subtitle)
        stack.setCustomSpacing(16, after: rows)
        stack.setCustomSpacing(18, after: note)
        stack.edgeInsets = NSEdgeInsets(top: 28, left: 22, bottom: 20, right: 22)
        stack.translatesAutoresizingMaskIntoConstraints = false

        background.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.topAnchor.constraint(equalTo: background.topAnchor),
            stack.bottomAnchor.constraint(equalTo: background.bottomAnchor),
            stack.leadingAnchor.constraint(equalTo: background.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: background.trailingAnchor),
            stack.widthAnchor.constraint(equalToConstant: width),
            buttons.widthAnchor.constraint(equalToConstant: width - 44),
        ])
        panel.contentView = background
        panel.setContentSize(background.fittingSize)
        panel.center()

        panel.isReleasedWhenClosed = false
        showing = panel
        panel.orderFrontRegardless()
        panel.makeKeyAndOrderFront(nil)
        NSApp.activate()
    }

    static func tell(_ alert: NSAlert) {
        if alert.buttons.isEmpty { alert.addButton(withTitle: "OK") }
        alert.layout()
        let window = alert.window
        window.isReleasedWhenClosed = false
        var handlers: [ClosureButton.Handler] = []
        for b in alert.buttons {
            let closer = ClosureButton.Handler {
                window.orderOut(nil)
                told.removeAll { $0.window === window }
            }
            handlers.append(closer)
            b.target = closer
            b.action = #selector(ClosureButton.Handler.fire)
        }
        told.append((window, handlers))
        window.center()
        window.orderFrontRegardless()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate()
    }

    private static var told: [(window: NSWindow, handlers: [ClosureButton.Handler])] = []

    private static func row(_ symbol: String, _ text: String) -> NSView {
        let image = NSImageView()
        image.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        image.contentTintColor = .secondaryLabelColor
        image.symbolConfiguration = .init(pointSize: 13, weight: .regular)
        image.imageAlignment = .alignCenter
        image.translatesAutoresizingMaskIntoConstraints = false
        image.widthAnchor.constraint(equalToConstant: 18).isActive = true
        let label = NSTextField(labelWithString: text)
        label.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        let line = NSStackView(views: [image, label])
        line.orientation = .horizontal
        line.alignment = .centerY
        line.spacing = 8
        return line
    }

    private static func button(_ title: String, key: String,
                               action: @escaping () -> Void) -> NSButton {
        let b = ClosureButton(title: title, target: nil, action: nil)
        b.bezelStyle = .push
        b.controlSize = .large
        b.keyEquivalent = key
        b.handler = action
        b.target = b
        b.action = #selector(ClosureButton.fire)
        return b
    }
}

private final class ClosureButton: NSButton {
    var handler: (() -> Void)?
    @objc func fire() { handler?() }

    final class Handler: NSObject {
        let run: () -> Void
        init(_ run: @escaping () -> Void) { self.run = run }
        @objc func fire() { run() }
    }
}
