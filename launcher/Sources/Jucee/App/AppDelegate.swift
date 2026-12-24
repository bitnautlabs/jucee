import AppKit
import Foundation
import OSLog

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationWillFinishLaunching(_ notification: Notification) {
        enforceSingleton()
    }

    private func enforceSingleton() {
        let bundleID = Bundle.main.bundleIdentifier ?? "com.jucee.launcher"
        let running = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
            .filter { $0 != NSRunningApplication.current }
        if !running.isEmpty {
            exit(0)
        }
    }

    private var replacementTimer: Timer?
    private var missingBundleChecks = 0
    private var openConsoleOnReady = false
    private var startupFailureAlertPending = false
    private var startupFailureAlertInFlight = false
    private weak var startupFailureAlertWindow: NSWindow?
    private var startupCrashCount = 0
    private var lastObservedServerState: LauncherState = .stopped
    private var bypassQuitPrompt = false
    private var quitPromptInFlight = false
    private weak var quitPromptSheetWindow: NSWindow?
    private var systemPoweringOff = false
    private var didShutdownTeardown = false
    private var clusterKeyRegistered = false

    private func ensureStartAtLoginIfClustered() {
        guard !clusterKeyRegistered else { return }
        let keyURL = StartAtLoginPolicy.clusterKeyURL(home: ServerLauncher.homeDirectory)
        let hasKey = FileManager.default.fileExists(atPath: keyURL.path)
        if StartAtLoginPolicy.shouldAutoRegister(
            arguments: CommandLine.arguments,
            hasClusterKey: hasKey,
            optedOut: MenuBarManager.shared.isStartAtLoginOptedOut
        ) {
            MenuBarManager.shared.registerStartAtLoginIfNeeded()
            if hasKey { clusterKeyRegistered = true }
        }
    }

    private func terminateImmediately() {
        bypassQuitPrompt = true
        NSApp.terminate(nil)
    }

    private func watchForReplacement() {
        guard let exe = Bundle.main.executableURL else { return }
        let started = Date()
        replacementTimer = Watch.every(5) { [weak self] _ in
            self?.ensureStartAtLoginIfClustered()
            let fm = FileManager.default
            if !fm.fileExists(atPath: exe.path) {
                guard let self else { return }
                self.missingBundleChecks += 1
                if self.missingBundleChecks >= 2 {
                    os_log(.info, "the app bundle was removed; quitting")
                    self.terminateImmediately()
                }
                return
            }
            self?.missingBundleChecks = 0
            let attrs = try? fm.attributesOfItem(atPath: exe.path)
            guard let modified = attrs?[.modificationDate] as? Date else { return }
            if modified > started.addingTimeInterval(2) {
                os_log(.info, "the installed app is newer than this process; restarting into it")
                ServerLauncher.relaunchAfterExit(background: !ConsoleWindow.shared.isOpen)
                self?.terminateImmediately()
            }
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        ProcessInfo.processInfo.disableAutomaticTermination(
            "the menu bar item is the product")
        ProcessInfo.processInfo.disableSuddenTermination()

        NSWorkspace.shared.notificationCenter.addObserver(
            self,
            selector: #selector(workspaceWillPowerOff(_:)),
            name: NSWorkspace.willPowerOffNotification,
            object: nil
        )

        let defaultLaunch = (notification.userInfo?[NSApplication.launchIsDefaultUserInfoKey] as? Bool) ?? false
        let event = NSAppleEventManager.shared().currentAppleEvent
        let propData = event?.eventID == kAEOpenApplication
            ? event?.paramDescriptor(forKeyword: keyAEPropData)?.enumCodeValue
            : nil
        if MoveToApplications.promptIfNeeded(appleEventPropData: propData) {
            return
        }

        watchForReplacement()

        MenuBarManager.shared.setUp()
        NSApp.mainMenu = MainMenu.make(quitTarget: self)
        FirstRun.shared.noteLaunch(
            home: ServerLauncher.homeDirectory,
            arguments: CommandLine.arguments,
            appleEventPropData: propData
        )
        if CommandLine.arguments.contains("--background") {
            ThunderboltSetup.shared.leaveOfferToSetup()
        }
        ensureStartAtLoginIfClustered()
        openConsoleOnReady = FirstRunPolicy.shouldOpenConsoleOnLaunch(
            arguments: CommandLine.arguments,
            isDefaultLaunch: defaultLaunch,
            appleEventPropData: propData,
            wizardPending: FirstRun.shared.isPending
        )
        let waitingForInitialWindow = FirstRun.shared.isPending || openConsoleOnReady
        startupFailureAlertPending = waitingForInitialWindow
        lastObservedServerState = ServerLauncher.shared.state
        if waitingForInitialWindow {
            ServerLauncher.shared.addStateListener { [weak self] in
                guard let self else { return }
                let state = ServerLauncher.shared.state
                let enteredCrash = state == .crashed && self.lastObservedServerState != .crashed
                self.lastObservedServerState = state
                if state == .running {
                    self.startupFailureAlertPending = false
                    self.startupCrashCount = 0
                    self.dismissStartupFailureAlert()
                    if self.openConsoleOnReady, let url = ServerLauncher.shared.consoleURL {
                        self.openConsoleOnReady = false
                        ConsoleWindow.shared.show(url)
                    }
                    return
                }
                if enteredCrash {
                    self.startupCrashCount += 1
                }
                if FirstRunPolicy.shouldAlertStartupFailure(
                    waitingForInitialWindow: self.startupFailureAlertPending,
                    serverCrashed: state == .crashed,
                    crashCount: self.startupCrashCount,
                    hasHardFailure: ServerLauncher.shared.lastFailure != nil,
                    alreadyPresented: self.startupFailureAlertInFlight
                ) {
                    self.startupFailureAlertPending = false
                    self.startupFailureAlertInFlight = true
                    DispatchQueue.main.async { [weak self] in
                        self?.presentStartupFailureAlert()
                    }
                }
            }
        }
        if !ServerLauncher.shared.adoptRunningServerIfPresent(),
           ServerLauncher.shared.state == .stopped {
            ServerLauncher.shared.start()
        }
        if ServerLauncher.shared.state == .running {
            startupFailureAlertPending = false
            if openConsoleOnReady, let url = ServerLauncher.shared.consoleURL {
                openConsoleOnReady = false
                ConsoleWindow.shared.show(url)
            }
        }
        ThunderboltSetup.shared.onChange = {
            MenuBarManager.shared.refresh()
            ConsoleWindow.shared.thunderboltChanged(needed: ThunderboltSetup.shared.needed)
        }
        ThunderboltSetup.shared.start()
        AppleAccountTrust.shared.start()
    }

    private func dismissStartupFailureAlert() {
        guard let window = startupFailureAlertWindow, NSApp.modalWindow === window else { return }
        NSApp.abortModal()
    }

    private func presentStartupFailureAlert() {
        guard !systemPoweringOff else {
            startupFailureAlertInFlight = false
            return
        }
        guard ServerLauncher.shared.state == .crashed else {
            startupFailureAlertInFlight = false
            if ServerLauncher.shared.state != .running {
                startupFailureAlertPending = true
            }
            return
        }
        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.icon = NSApp.applicationIconImage
        alert.messageText = "Jucee couldn't start"
        alert.informativeText = FirstRunPolicy.startupFailureMessage(
            detail: ServerLauncher.shared.startFailure
        )
        alert.addButton(withTitle: "Try Again")
        alert.addButton(withTitle: "Open Log")
        let quitButton = alert.addButton(withTitle: "Quit")
        quitButton.hasDestructiveAction = true
        NSApp.activate(ignoringOtherApps: true)
        startupFailureAlertWindow = alert.window
        let response = alert.runModal()
        startupFailureAlertWindow = nil
        startupFailureAlertInFlight = false
        if systemPoweringOff {
            terminateImmediately()
            return
        }
        if response == .abort {
            return
        }
        switch response {
        case .alertFirstButtonReturn:
            startupCrashCount = 0
            ServerLauncher.shared.clearPortFailure()
            guard ServerLauncher.shared.state != .running else { return }
            startupFailureAlertPending = true
            if ServerLauncher.shared.canStart {
                ServerLauncher.shared.start()
            }
            if ServerLauncher.shared.state == .crashed, !startupFailureAlertInFlight {
                startupFailureAlertPending = false
                startupFailureAlertInFlight = true
                DispatchQueue.main.async { [weak self] in
                    self?.presentStartupFailureAlert()
                }
            }
        case .alertSecondButtonReturn:
            let log = ServerLauncher.logURL
            if FileManager.default.fileExists(atPath: log.path) {
                NSWorkspace.shared.open(log)
            } else {
                let dir = log.deletingLastPathComponent()
                try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                if FileManager.default.fileExists(atPath: dir.path) {
                    NSWorkspace.shared.open(dir)
                } else {
                    NSWorkspace.shared.open(dir.deletingLastPathComponent())
                }
            }
        default:
            terminateImmediately()
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        let launcher = ServerLauncher.shared
        guard let url = launcher.consoleURL ?? launcher.currentPlan?.consoleURL else { return true }
        ConsoleWindow.shared.show(url)
        return false
    }

    @objc private func workspaceWillPowerOff(_ notification: Notification) {
        systemPoweringOff = true
        dismissStartupFailureAlert()
        if quitPromptInFlight {
            if let sheet = quitPromptSheetWindow,
               let host = sheet.sheetParent ?? ConsoleWindow.shared.alertWindow {
                host.endSheet(sheet, returnCode: .abort)
            } else {
                NSApp.abortModal()
            }
        }
    }

    @objc func quitFromMainMenu(_ sender: Any?) {
        requestQuit(source: .mainMenu)
    }

    private var serverIsActive: Bool {
        let state = ServerLauncher.shared.state
        return state == .running || state == .starting
    }

    private func quitSourceFromCurrentAppleEvent() -> QuitSource {
        guard let event = NSAppleEventManager.shared().currentAppleEvent,
              event.eventID == kAEQuitApplication else {
            return .programmatic
        }
        let reasonKey = AEKeyword(QuitPolicy.quitReasonKeyword)
        let reasonDesc = event.attributeDescriptor(forKeyword: reasonKey)
            ?? event.paramDescriptor(forKeyword: reasonKey)
        let quitReason = reasonDesc?.enumCodeValue
        let senderPID = event.attributeDescriptor(forKeyword: AEKeyword(QuitPolicy.senderPIDKeyword))?.int32Value ?? 0
        let senderBundleID = senderPID > 0
            ? NSRunningApplication(processIdentifier: senderPID)?.bundleIdentifier
            : nil
        return QuitPolicy.source(quitReason: quitReason, senderBundleID: senderBundleID)
    }

    private func fetchActiveModel(_ completion: @escaping (String?) -> Void) {
        guard let consoleURL = ServerLauncher.shared.consoleURL,
              let url = URL(string: "instance", relativeTo: consoleURL) else {
            DispatchQueue.main.async { completion(nil) }
            return
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 0.5
        request.cachePolicy = .reloadIgnoringLocalCacheData
        URLSession.shared.dataTask(with: request) { data, _, _ in
            let model = QuitPolicy.activeModel(fromInstanceData: data)
            DispatchQueue.main.async { completion(model) }
        }.resume()
    }

    private enum QuitChoice {
        case keepRunning
        case quit
        case cancel
    }

    private func presentQuitAlert(action: QuitAction, completion: @escaping (QuitChoice, Bool) -> Void) {
        let alert = NSAlert()
        alert.icon = NSApp.applicationIconImage
        switch action {
        case .askKeepRunningOrQuit(let prompt):
            alert.messageText = prompt.title
            alert.informativeText = prompt.message
            alert.addButton(withTitle: "Keep Running in Background")
            let quitButton = alert.addButton(withTitle: "Quit Jucee")
            quitButton.hasDestructiveAction = true
            let cancelButton = alert.addButton(withTitle: "Cancel")
            cancelButton.keyEquivalent = "\u{1b}"
        case .confirmQuitWithModel(let prompt):
            alert.messageText = prompt.title
            alert.informativeText = prompt.message
            let keepButton = alert.addButton(withTitle: "Keep Running")
            keepButton.keyEquivalent = "\r"
            let quitButton = alert.addButton(withTitle: "Quit Jucee")
            quitButton.hasDestructiveAction = true
        case .terminateImmediately:
            completion(.quit, false)
            return
        }

        let mapResponse: (NSApplication.ModalResponse) -> QuitChoice = { [weak self] response in
            if self?.systemPoweringOff == true { return .quit }
            switch action {
            case .askKeepRunningOrQuit:
                switch response {
                case .alertFirstButtonReturn: return .keepRunning
                case .alertSecondButtonReturn: return .quit
                default: return .cancel
                }
            case .confirmQuitWithModel:
                return response == .alertSecondButtonReturn ? .quit : .keepRunning
            case .terminateImmediately:
                return .quit
            }
        }

        if let window = ConsoleWindow.shared.alertWindow,
           window.isVisible, !window.isMiniaturized, window.attachedSheet == nil {
            NSApp.activate(ignoringOtherApps: true)
            quitPromptSheetWindow = alert.window
            alert.beginSheetModal(for: window) { [weak self] response in
                self?.quitPromptSheetWindow = nil
                completion(mapResponse(response), true)
            }
        } else {
            NSApp.activate(ignoringOtherApps: true)
            quitPromptSheetWindow = nil
            let response = alert.runModal()
            completion(mapResponse(response), false)
        }
    }

    func requestQuit(source: QuitSource) {
        if systemPoweringOff || source == .programmatic || !serverIsActive {
            terminateImmediately()
            return
        }
        guard !quitPromptInFlight, !ConsoleWindow.shared.isClosingForBackground else { return }
        quitPromptInFlight = true
        fetchActiveModel { [weak self] loadedModel in
            guard let self else { return }
            let action = QuitPolicy.decide(
                source: source,
                consoleOpen: ConsoleWindow.shared.isOpen,
                serverRunning: self.serverIsActive,
                loadedModel: loadedModel,
                systemPoweringOff: self.systemPoweringOff
            )
            if action == .terminateImmediately {
                self.quitPromptInFlight = false
                self.terminateImmediately()
                return
            }
            self.presentQuitAlert(action: action) { choice, presentedAsSheet in
                self.quitPromptInFlight = false
                switch choice {
                case .keepRunning:
                    if case .askKeepRunningOrQuit = action {
                        ConsoleWindow.shared.closeForBackground(afterAlertSheet: presentedAsSheet)
                    }
                case .quit:
                    self.terminateImmediately()
                case .cancel:
                    break
                }
            }
        }
    }

    private func performShutdownTeardown() {
        guard !didShutdownTeardown else { return }
        didShutdownTeardown = true
        ConsoleWindow.shared.noteTerminating()
        ConsoleWindow.shared.stopCodingTerminal()
        ServerLauncher.shared.handOffStagedUpdate()
        os_log(.info, "quitting; stopping the server")
        ServerLauncher.shared.stopAndWait(timeout: 5)
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if bypassQuitPrompt || systemPoweringOff || ServerLauncher.shared.handingOff {
            performShutdownTeardown()
            return .terminateNow
        }
        let source = quitSourceFromCurrentAppleEvent()
        if source == .programmatic || !serverIsActive {
            performShutdownTeardown()
            return .terminateNow
        }
        if quitPromptInFlight || ConsoleWindow.shared.isClosingForBackground {
            return .terminateCancel
        }
        quitPromptInFlight = true
        fetchActiveModel { [weak self] loadedModel in
            guard let self else {
                NSApp.reply(toApplicationShouldTerminate: true)
                return
            }
            let action = QuitPolicy.decide(
                source: source,
                consoleOpen: ConsoleWindow.shared.isOpen,
                serverRunning: self.serverIsActive,
                loadedModel: loadedModel,
                systemPoweringOff: self.systemPoweringOff
            )
            if action == .terminateImmediately {
                self.quitPromptInFlight = false
                self.performShutdownTeardown()
                NSApp.reply(toApplicationShouldTerminate: true)
                return
            }
            self.presentQuitAlert(action: action) { choice, presentedAsSheet in
                self.quitPromptInFlight = false
                switch choice {
                case .keepRunning:
                    NSApp.reply(toApplicationShouldTerminate: false)
                    if case .askKeepRunningOrQuit = action {
                        ConsoleWindow.shared.closeForBackground(afterAlertSheet: presentedAsSheet)
                    }
                case .quit:
                    self.performShutdownTeardown()
                    NSApp.reply(toApplicationShouldTerminate: true)
                case .cancel:
                    NSApp.reply(toApplicationShouldTerminate: false)
                }
            }
        }
        return .terminateLater
    }
}
