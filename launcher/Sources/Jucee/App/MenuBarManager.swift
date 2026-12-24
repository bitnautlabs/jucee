import AppKit
import Foundation
import OSLog
import ServiceManagement

private final class MenuBarStatusView: NSView {
    private let dotView = NSImageView()
    private let label = NSTextField(labelWithString: "")

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        autoresizingMask = [.width]
        dotView.translatesAutoresizingMaskIntoConstraints = false
        dotView.imageScaling = .scaleProportionallyDown
        label.translatesAutoresizingMaskIntoConstraints = false
        label.font = NSFont.menuFont(ofSize: 0)
        label.textColor = .labelColor
        label.lineBreakMode = .byTruncatingTail
        addSubview(dotView)
        addSubview(label)
        NSLayoutConstraint.activate([
            dotView.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 14),
            dotView.centerYAnchor.constraint(equalTo: centerYAnchor),
            dotView.widthAnchor.constraint(equalToConstant: 10),
            dotView.heightAnchor.constraint(equalToConstant: 10),
            label.leadingAnchor.constraint(equalTo: dotView.trailingAnchor, constant: 8),
            label.trailingAnchor.constraint(lessThanOrEqualTo: trailingAnchor, constant: -14),
            label.centerYAnchor.constraint(equalTo: centerYAnchor),
        ])
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError()
    }

    func update(text: String, dot: NSImage?) {
        label.stringValue = text
        dotView.image = dot
        let fittingWidth = max(200, ceil(label.intrinsicContentSize.width) + 46)
        frame = NSRect(x: 0, y: 0, width: fittingWidth, height: 22)
    }
}

final class MenuBarManager: NSObject {
    static let shared = MenuBarManager()

    private var statusItem: NSStatusItem?
    private var stateLineItem: NSMenuItem?
    private var stateLineView: MenuBarStatusView?
    private var detailLineItem: NSMenuItem?
    private var startItem: NSMenuItem?
    private var stopItem: NSMenuItem?
    private var consoleItem: NSMenuItem?
    private var browserItem: NSMenuItem?
    private var setupItem: NSMenuItem?
    private var thunderboltItem: NSMenuItem?
    private var portItem: NSMenuItem?
    private var atLoginItem: NSMenuItem?
    private var topSeparator: NSMenuItem?
    private var consoleSeparator: NSMenuItem?

    private static func symbol(_ name: String) -> NSImage? {
        NSImage(systemSymbolName: name, accessibilityDescription: nil)
    }

    private static func markResource(named name: String) -> NSImage? {
        if let resourceURL = Bundle.main.resourceURL?.appendingPathComponent("\(name).png"),
           let image = NSImage(contentsOf: resourceURL) {
            return image
        }
        if let url = Bundle.module.url(forResource: name, withExtension: "png"),
           let image = NSImage(contentsOf: url) {
            return image
        }
        return nil
    }

    private static let markImage: NSImage? = markResource(named: "jucee")
    private static let markOutlineImage: NSImage? = markResource(named: "jucee-outline")

    private static func renderMark(_ base: NSImage?, height: CGFloat) -> NSImage? {
        guard let base, base.size.height > 0 else { return nil }
        let size = NSSize(
            width: (height * base.size.width / base.size.height).rounded(),
            height: height
        )
        let image = NSImage(size: size, flipped: false) { rect in
            base.draw(in: rect)
            return true
        }
        image.isTemplate = true
        return image
    }

    private static func renderTintedMark(
        _ base: NSImage?, color: NSColor, height: CGFloat
    ) -> NSImage? {
        guard let base, base.size.height > 0 else { return nil }
        let size = NSSize(
            width: (height * base.size.width / base.size.height).rounded(),
            height: height
        )
        let image = NSImage(size: size, flipped: false) { rect in
            base.draw(in: rect)
            color.setFill()
            rect.fill(using: .sourceAtop)
            return true
        }
        image.isTemplate = false
        return image
    }

    private static func renderSymbol(_ name: String, color: NSColor, height: CGFloat) -> NSImage? {
        let config = NSImage.SymbolConfiguration(pointSize: height * 0.75, weight: .regular)
            .applying(NSImage.SymbolConfiguration(paletteColors: [color]))
        let image = NSImage(systemSymbolName: name, accessibilityDescription: "Jucee")?
            .withSymbolConfiguration(config)
        image?.isTemplate = false
        return image
    }

    private override init() {
        super.init()
    }

    func setUp() {
        guard statusItem == nil else {
            refresh()
            return
        }

        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        guard statusItem?.button != nil else {
            os_log(.info, "Failed to create status item button")
            return
        }

        let menu = NSMenu()
        menu.autoenablesItems = false

        let stateLine = NSMenuItem(title: "Jucee", action: nil, keyEquivalent: "")
        let statusView = MenuBarStatusView(frame: NSRect(x: 0, y: 0, width: 220, height: 22))
        stateLine.view = statusView
        stateLine.isEnabled = false
        menu.addItem(stateLine)
        stateLineItem = stateLine
        stateLineView = statusView

        let detailLine = NSMenuItem(title: "", action: nil, keyEquivalent: "")
        detailLine.isEnabled = false
        detailLine.isHidden = true
        menu.addItem(detailLine)
        detailLineItem = detailLine

        let top = NSMenuItem.separator()
        menu.addItem(top)
        topSeparator = top

        let start = NSMenuItem(title: "Start", action: #selector(startServer), keyEquivalent: "")
        start.target = self
        start.image = Self.symbol("play.circle")
        menu.addItem(start)
        startItem = start

        let stop = NSMenuItem(title: "Stop", action: #selector(stopServer), keyEquivalent: "")
        stop.target = self
        stop.image = Self.symbol("stop.circle")
        menu.addItem(stop)
        stopItem = stop

        let consoleSep = NSMenuItem.separator()
        menu.addItem(consoleSep)
        consoleSeparator = consoleSep

        let console = NSMenuItem(title: "Open Console", action: #selector(openConsole), keyEquivalent: "")
        console.target = self
        console.image = Self.symbol("macwindow")
        menu.addItem(console)
        consoleItem = console

        let browser = NSMenuItem(title: "Open in Browser", action: #selector(openConsoleInBrowser),
                                 keyEquivalent: "")
        browser.target = self
        browser.image = Self.symbol("globe")
        menu.addItem(browser)
        browserItem = browser

        let setup = NSMenuItem(title: "Setup Wizard…", action: #selector(openSetupWizard),
                               keyEquivalent: "")
        setup.target = self
        setup.image = Self.symbol("wand.and.stars")
        menu.addItem(setup)
        setupItem = setup

        let atLogin = NSMenuItem(title: "Start at Login",
                                 action: #selector(toggleStartAtLogin), keyEquivalent: "")
        atLogin.target = self
        atLogin.image = Self.symbol("clock.arrow.circlepath")
        menu.addItem(atLogin)
        atLoginItem = atLogin

        let thunderbolt = NSMenuItem(title: "Set Up Thunderbolt…",
                                     action: #selector(setUpThunderbolt), keyEquivalent: "")
        thunderbolt.target = self
        thunderbolt.image = Self.symbol("bolt.horizontal.circle")
        thunderbolt.isHidden = true
        menu.addItem(thunderbolt)
        thunderboltItem = thunderbolt

        let portRow = NSMenuItem(title: "Change Port…", action: #selector(changePort), keyEquivalent: "")
        portRow.target = self
        portRow.image = Self.symbol("number.circle")
        portRow.isHidden = true
        menu.addItem(portRow)
        portItem = portRow

        menu.addItem(NSMenuItem.separator())

        let quit = NSMenuItem(title: "Quit Jucee", action: #selector(quitApp), keyEquivalent: "q")
        quit.target = self
        quit.image = Self.symbol("power")
        menu.addItem(quit)

        statusItem?.menu = menu

        ServerLauncher.shared.addStateListener { [weak self] in
            DispatchQueue.main.async { self?.refresh() }
        }
        refresh()
        os_log(.info, "Menu bar setUp complete")
    }

    func refresh() {
        let launcher = ServerLauncher.shared
        updateIcon(for: launcher.state)
        updateMenuItems(for: launcher)
        refreshLoginItem()
    }

    private func updateIcon(for state: LauncherState) {
        guard let button = statusItem?.button else { return }
        let image: NSImage?
        switch MenuBarIconPolicy.style(for: state) {
        case .markFilled:
            image = Self.renderMark(Self.markImage, height: 18)
        case .markStarting:
            image = Self.renderTintedMark(Self.markImage, color: .systemOrange, height: 18)
                ?? Self.renderMark(Self.markImage, height: 18)
        case .markStopped:
            image = Self.renderMark(Self.markOutlineImage, height: 18)
                ?? Self.renderTintedMark(Self.markImage, color: .systemGray, height: 18)
        case .crashed:
            image = Self.renderSymbol("exclamationmark.triangle.fill", color: .systemRed, height: 18)
        }
        button.image = image
        button.imageScaling = .scaleNone
    }

    private func updateMenuItems(for launcher: ServerLauncher) {
        let label = MenuBarTextPolicy.label(for: launcher.state)
        let color: NSColor
        switch label {
        case .inactive: color = .secondaryLabelColor
        case .starting, .stopping: color = .systemOrange
        case .running: color = .systemGreen
        case .crashed: color = .systemRed
        }
        let console: String? = launcher.consoleURL.map { "\($0.host ?? "127.0.0.1"):\($0.port ?? 0)" }
        let text = MenuBarTextPolicy.text(for: label, console: console)
        let dot = Self.renderSymbol("circle.fill", color: color, height: 10)

        stateLineItem?.title = text
        stateLineView?.update(text: text, dot: dot)

        var detail = launcher.displayFailure
        if launcher.updateArmed {
            detail = "update staged: it installs when nothing is loaded"
        }
        if detail == nil, let target = launcher.launchTargetDescription {
            detail = "server: \(target)"
        }
        if let detail {
            detailLineItem?.attributedTitle = NSAttributedString(
                string: detail,
                attributes: [
                    .foregroundColor: NSColor.secondaryLabelColor,
                    .font: NSFont.menuFont(ofSize: 11),
                ]
            )
        }
        detailLineItem?.isHidden = detail == nil

        let showStart = MenuBarTextPolicy.showsStart(launcher.state) && launcher.canStart
        let showStop = MenuBarTextPolicy.showsStop(launcher.state) && launcher.canStop
        let consoleReady = launcher.consoleURL != nil
        let showConsole = MenuBarTextPolicy.showsConsole(launcher.state, consoleReady: consoleReady)

        startItem?.isHidden = !showStart
        stopItem?.isHidden = !showStop
        startItem?.isEnabled = showStart
        stopItem?.isEnabled = showStop
        consoleItem?.isHidden = !showConsole
        consoleItem?.isEnabled = showConsole
        browserItem?.isHidden = !showConsole
        browserItem?.isEnabled = showConsole
        setupItem?.isHidden = !showConsole
        setupItem?.isEnabled = showConsole

        let actionsVisible = showStart || showStop
        topSeparator?.isHidden = !(actionsVisible || showConsole)
        consoleSeparator?.isHidden = !(showConsole && actionsVisible)
        thunderboltItem?.isHidden = !ThunderboltSetup.shared.needed
        portItem?.isHidden = !Self.portTaken(ServerLauncher.shared.lastFailure)
    }

    static func portTaken(_ failure: String?) -> Bool {
        ServerLauncher.portTaken(failure)
    }

    @objc private func startServer() {
        os_log(.info, "Start from menu")
        ServerLauncher.shared.start()
    }

    @objc private func stopServer() {
        os_log(.info, "Stop from menu")
        Task { await ServerLauncher.shared.stop() }
    }

    @objc private func setUpThunderbolt() {
        ThunderboltSetup.shared.offer()
    }

    @objc private func changePort() {
        let home = ServerLauncher.homeDirectory
        let now = PortSetting.current(home: home)
        let alert = NSAlert()
        alert.messageText = "Change Port"
        alert.informativeText = (ServerLauncher.shared.lastFailure.map { $0.prefix(1).uppercased() + $0.dropFirst() + ". " } ?? "")
            + "Jucee starts on the port below; the other Macs of a cluster find it by Bonjour."
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 120, height: 24))
        field.stringValue = String(now == 65535 ? now - 1 : now + 1)
        alert.accessoryView = field
        alert.addButton(withTitle: "Start on This Port")
        alert.addButton(withTitle: "Cancel")
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        guard let port = Int(field.stringValue.trimmingCharacters(in: .whitespaces)),
              (1024...49151).contains(port) else {
            let bad = NSAlert()
            bad.messageText = "A port is a number from 1024 to 49151."
            bad.runModal()
            return
        }
        try? PortSetting.write(port, home: home)
        ServerLauncher.shared.clearPortFailure()
        ServerLauncher.shared.start()
    }

    @objc private func openConsole() {
        guard let url = ServerLauncher.shared.consoleURL else { return }
        os_log(.info, "Opening console at %{public}@", "\(url)")
        ConsoleWindow.shared.show(url)
    }

    @objc private func openSetupWizard() {
        guard let url = ServerLauncher.shared.consoleURL else { return }
        os_log(.info, "Opening setup wizard at %{public}@", "\(url)")
        ConsoleWindow.shared.openSetup(url)
    }

    @objc private func openConsoleInBrowser() {
        guard let url = ServerLauncher.shared.consoleURL else { return }
        os_log(.info, "Opening console in the browser at %{public}@", "\(url)")
        NSWorkspace.shared.open(url)
    }

    private static let optedOutKey = "startAtLoginOptedOut"

    var isStartAtLoginOptedOut: Bool {
        UserDefaults.standard.bool(forKey: Self.optedOutKey)
    }

    func registerStartAtLoginIfNeeded() {
        if isStartAtLoginOptedOut { return }
        let service = SMAppService.mainApp
        switch service.status {
        case .notRegistered, .notFound:
            do {
                try service.register()
                os_log(.info, "Start at login: registered automatically for cluster Mac")
            } catch {
                os_log(.error, "Start at login auto-register failed: %{public}@", error.localizedDescription)
            }
            refreshLoginItem()
        default:
            break
        }
    }

    @objc private func toggleStartAtLogin() {
        let service = SMAppService.mainApp
        do {
            switch service.status {
            case .enabled, .requiresApproval:
                try service.unregister()
                UserDefaults.standard.set(true, forKey: Self.optedOutKey)
                os_log(.info, "Start at login: unregistered")
            case .notRegistered, .notFound:
                try service.register()
                UserDefaults.standard.set(false, forKey: Self.optedOutKey)
                os_log(.info, "Start at login: registered")
            @unknown default:
                try service.register()
                UserDefaults.standard.set(false, forKey: Self.optedOutKey)
                os_log(.info, "Start at login: registered (unknown service status)")
            }
        } catch {
            os_log(.error, "Start at login failed: %{public}@", error.localizedDescription)
        }
        refreshLoginItem()
    }

    private func refreshLoginItem() {
        guard let item = atLoginItem else { return }
        let status: StartAtLoginStatus
        switch SMAppService.mainApp.status {
        case .enabled: status = .enabled
        case .requiresApproval: status = .needsApproval
        case .notRegistered, .notFound: status = .notRegistered
        @unknown default: status = .notRegistered
        }
        let row = StartAtLoginPolicy.row(for: status)
        item.state = row.isOn ? .on : .off
    }

    @objc private func quitApp() {
        os_log(.info, "Quitting from menu")
        if let appDelegate = NSApp.delegate as? AppDelegate {
            appDelegate.requestQuit(source: .statusMenu)
        } else {
            NSApp.terminate(nil)
        }
    }
}
