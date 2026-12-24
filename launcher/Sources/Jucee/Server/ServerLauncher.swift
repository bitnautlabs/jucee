import AppKit
import Foundation
import OSLog

enum LauncherState: Equatable {
    case stopped
    case starting
    case running
    case stopping
    case crashed

    func allows(_ next: LauncherState) -> Bool {
        switch next {
        case .stopped: return true
        case .starting: return self == .stopped || self == .crashed
        case .running: return self != .stopping
        case .stopping: return self == .starting || self == .running || self == .crashed
        case .crashed: return self != .stopping
        }
    }
}

final class ServerLauncher {
    static let shared = ServerLauncher()

    var codingTerminalActive = false

    private(set) var state: LauncherState = .stopped {
        didSet {
            guard state != oldValue else { return }
            os_log(.info, "launcher state: %{public}@", String(describing: state))
            if state == .running { startUpdateWatch() } else if state != .starting { stopUpdateWatch() }
            notifyListeners()
        }
    }

    private func move(to next: LauncherState) {
        guard state.allows(next) else {
            os_log(.error, "launcher state: %{public}@ to %{public}@ refused",
                   String(describing: state), String(describing: next))
            return
        }
        state = next
    }

    private(set) var consoleURL: URL? {
        didSet { guard consoleURL != oldValue else { return }; notifyListeners() }
    }

    private(set) var lastFailure: String? {
        didSet { guard lastFailure != oldValue else { return }; notifyListeners() }
    }

    private(set) var updateFailure: String? {
        didSet { guard updateFailure != oldValue else { return }; notifyListeners() }
    }

    private(set) var lastServerMessage: String?

    var startFailure: String? {
        if let lastFailure { return lastFailure }
        return state == .crashed ? lastServerMessage : nil
    }

    var displayFailure: String? {
        startFailure ?? updateFailure
    }

    private var stateListeners: [() -> Void] = []

    private var process: Process?
    private var adoptedPID: pid_t?
    private(set) var updateArmed = false
    private var updateArmedAt: UpdateInstaller.ArmedUpdate?
    private var plan: LaunchContract.Plan?
    private var stdoutSource: DispatchSourceRead?
    private var stderrSource: DispatchSourceRead?
    private let logQueue = DispatchQueue(label: "com.jucee.launcher.log")
    private var logWriteHandle: FileHandle?
    private var logBytesWritten = 0
    private static let logRotateCap = 8 * 1024 * 1024
    private var launchToken: UInt64 = 0
    private var updateTimer: Timer?
    private(set) var handingOff = false
    private var restartPolicy = ServerRestartPolicy()
    private var restartWorkItem: DispatchWorkItem?
    private var startedAt: Date?
    private var portBlocked = false
    private var adoptedWatch: Timer?

    static let homeDirectory: URL = {
        if let home = ProcessInfo.processInfo.environment["HOME"], !home.isEmpty {
            return URL(fileURLWithPath: home, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
    }()

    static let logURL = homeDirectory
        .appendingPathComponent("Library/Logs/Jucee/jucee-engine.log")

    private init() {}

    func addStateListener(_ listener: @escaping () -> Void) {
        stateListeners.append(listener)
    }

    private func notifyListeners() {
        for listener in stateListeners { listener() }
    }

    var canStart: Bool { state == .stopped || state == .crashed }
    var canStop: Bool { process != nil || adoptedPID != nil }

    var currentPlan: LaunchContract.Plan? {
        LaunchContract.plan(
            resourceURL: Bundle.main.resourceURL,
            env: ProcessInfo.processInfo.environment,
            homeDirectory: Self.homeDirectory,
            storedPort: PortSetting.current(home: Self.homeDirectory)
        )
    }

    var launchTargetDescription: String? {
        guard let plan, plan.isOverride else { return nil }
        return plan.serverURL.path
    }

    func start() {
        guard state == .stopped || state == .crashed else { return }
        cancelRestart()
        stopAdoptedWatch()
        guard let plan = currentPlan else {
            lastFailure = "No server: this app has no bundle and DS4_SERVER is not set."
            move(to: .crashed)
            return
        }
        guard FileManager.default.isExecutableFile(atPath: plan.serverURL.path) else {
            lastFailure = "No jucee-engine at \(plan.serverURL.path)."
            move(to: .crashed)
            return
        }
        self.plan = plan

        killLeftovers()

        if let failure = lastFailure, !Self.portTaken(failure) {
            lastFailure = nil
        }
        portBlocked = false
        lastServerMessage = nil
        consoleURL = nil
        move(to: .starting)

        try? FileManager.default.createDirectory(
            at: plan.modelsDir, withIntermediateDirectories: true)

        let process = Process()
        process.qualityOfService = .userInteractive
        process.executableURL = plan.serverURL
        process.arguments = plan.arguments
        process.currentDirectoryURL = Self.homeDirectory

        prepareLogFile()
        launchToken &+= 1
        let token = launchToken

        let stdoutPipe = Pipe()
        process.standardOutput = stdoutPipe
        startReadingStdout(stdoutPipe.fileHandleForReading)

        let pipe = Pipe()
        process.standardError = pipe
        startReadingStderr(pipe.fileHandleForReading, token: token)

        process.terminationHandler = { [weak self] finished in
            DispatchQueue.main.async {
                guard let self, self.process === finished else { return }
                if self.state == .stopping {
                    self.finishStop()
                    return
                }
                if let began = self.startedAt {
                    self.restartPolicy.ranFor(Date().timeIntervalSince(began))
                }
                self.startedAt = nil
                self.teardownProcess()
                if finished.terminationStatus != 0 {
                    self.move(to: .crashed)
                } else {
                    self.move(to: .stopped)
                }
                self.scheduleRestart()
            }
        }

        self.process = process
        do {
            try process.run()
            try? stdoutPipe.fileHandleForWriting.close()
            try? pipe.fileHandleForWriting.close()
        } catch {
            try? stdoutPipe.fileHandleForWriting.close()
            try? pipe.fileHandleForWriting.close()
            teardownProcess()
            lastFailure = "Could not launch \(plan.serverURL.lastPathComponent): \(error.localizedDescription)"
            move(to: .crashed)
            return
        }

        self.startedAt = Date()
        os_log(.info, "launched %{public}@ %@",
               plan.serverURL.path, plan.arguments.joined(separator: " "))

        let launched = process
        DispatchQueue.main.asyncAfter(deadline: .now() + 20) { [weak self] in
            guard let self, self.state == .starting, self.process === launched else { return }
            if launched.isRunning, Self.isPortBound(plan.port) {
                self.consoleURL = plan.consoleURL
                self.move(to: .running)
            } else {
                self.move(to: .crashed)
            }
        }
    }

    private func scheduleRestart() {
        guard !portBlocked else { return }
        let delay = restartPolicy.nextDelay()
        os_log(.info, "the server exited unexpectedly; starting it again in %{public}.0f s",
               delay)
        let item = DispatchWorkItem { [weak self] in
            guard let self else { return }
            self.restartWorkItem = nil
            guard self.state == .crashed || self.state == .stopped else { return }
            self.start()
        }
        restartWorkItem = item
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: item)
    }

    private func watchAdopted(pid: pid_t) {
        adoptedWatch?.invalidate()
        adoptedWatch = Watch.every(3) { [weak self] _ in
            guard let self else { return }
            let delivered = kill(pid, 0) == 0
            switch AdoptedServerWatch.outcome(succeeded: delivered,
                                              failure: delivered ? 0 : errno) {
            case .stillRunning, .cannotSignal: return
            case .exited: break
            }
            self.adoptedWatch?.invalidate()
            self.adoptedWatch = nil
            guard self.adoptedPID == pid else { return }
            self.adoptedPID = nil
            self.teardownProcess()
            self.consoleURL = nil
            self.move(to: .crashed)
            os_log(.error, "the adopted server exited; starting one from this bundle")
            self.scheduleRestart()
        }
    }

    private func stopAdoptedWatch() {
        adoptedWatch?.invalidate()
        adoptedWatch = nil
    }

    private func cancelRestart() {
        restartWorkItem?.cancel()
        restartWorkItem = nil
    }

    private func pollForStagedUpdate() {
        guard !updateArmed,
              let plan,
              let url = URL(string: "http://127.0.0.1:\(plan.port)/models/pull") else { return }
        var request = URLRequest(url: url)
        request.timeoutInterval = 3
        request.cachePolicy = .reloadIgnoringLocalCacheData
        URLSession.shared.dataTask(with: request) { [weak self] data, _, _ in
            guard let self, let data,
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  object["app"] as? Bool == true,
                  object["staged"] as? Bool == true else { return }
            DispatchQueue.main.async { self.armStagedUpdate(port: plan.port) }
        }.resume()
    }

    private func installStagedUpdateWhenIdle() {
        guard updateArmed, !handingOff, let plan,
              let url = URL(string: "http://127.0.0.1:\(plan.port)/instance") else { return }
        var request = URLRequest(url: url)
        request.timeoutInterval = 3
        request.cachePolicy = .reloadIgnoringLocalCacheData
        URLSession.shared.dataTask(with: request) { [weak self] data, _, _ in
            guard let self else { return }
            let object = data.flatMap {
                try? JSONSerialization.jsonObject(with: $0) as? [String: Any]
            }
            guard UpdateInstaller.mayInstall(
                armed: self.updateArmed,
                installHeld: UpdateInstaller.installHeld(fromInstance: object)) else {
                return
            }
            DispatchQueue.main.async {
                guard !self.handingOff, !self.codingTerminalActive else { return }
                guard Self.stagedManifestOnDisk else {
                    self.disarmStagedUpdate()
                    return
                }
                self.handingOff = true
                os_log(.info, "a staged update and nothing running: restarting into it")
                NSApp.terminate(nil)
            }
        }.resume()
    }

    private static var stagedManifest: URL {
        URL(fileURLWithPath: homeDirectory.path)
            .appendingPathComponent(".jucee/updates/Jucee.app.json")
    }

    private static var stagedManifestOnDisk: Bool {
        FileManager.default.fileExists(atPath: stagedManifest.path)
    }

    private func disarmStagedUpdate() {
        guard updateArmed else { return }
        updateArmed = false
        updateArmedAt = nil
        os_log(.info, "the staged build is no longer on disk; the update is disarmed")
        notifyListeners()
    }

    private func armStagedUpdate(port: Int) {
        guard !updateArmed, plan != nil else { return }
        let home = Self.homeDirectory
        let manifest = Self.stagedManifest
        guard Self.stagedManifestOnDisk else {
            updateFailure = nil
            return
        }
        guard Self.bundleIsLaunchable(Bundle.main.bundleURL) else {
            updateFailure = "The staged update will not be installed: this app is not launchable."
            os_log(.error, "refusing to arm an update for an unlaunchable bundle")
            return
        }
        guard let installer = UpdateInstaller.bundledInstaller() else {
            updateFailure = "The staged update will not be installed: this app carries no installer."
            os_log(.error, "no update installer in the bundle; not arming")
            return
        }
        do {
            updateArmedAt = try UpdateInstaller.arm(
                manifest: manifest,
                installRoot: Bundle.main.bundleURL.deletingLastPathComponent(),
                installer: installer,
                port: port,
                pid: ProcessInfo.processInfo.processIdentifier,
                home: home)
            updateArmed = true
            updateFailure = nil
            os_log(.info, "update staged; it is installed when this app quits")
            notifyListeners()
        } catch {
            updateFailure = "The staged update could not be armed: \(error)"
            os_log(.error, "could not arm the staged update: %{public}@", "\(error)")
        }
    }

    func handOffStagedUpdate() {
        guard updateArmed, let armed = updateArmedAt else { return }
        guard Self.stagedManifestOnDisk else {
            disarmStagedUpdate()
            return
        }
        do {
            try UpdateInstaller.writeAgent(armed)
        } catch {
            os_log(.error, "the update agent could not be written: %{public}@", "\(error)")
            updateFailure = "The staged update could not be handed to the installer."
            return
        }
        if UpdateInstaller.load(plist: armed.plist) {
            os_log(.info, "the update agent is loaded; it installs once this app is gone")
        } else {
            try? FileManager.default.removeItem(at: armed.plist)
            os_log(.error, "the update agent could not be loaded; the update stays staged")
            updateFailure = "The staged update could not be handed to the installer."
        }
    }

    private func startUpdateWatch() {
        updateTimer?.invalidate()
        updateTimer = Watch.every(3) { [weak self] _ in
            self?.pollForStagedUpdate()
            self?.installStagedUpdateWhenIdle()
        }
    }

    private func stopUpdateWatch() {
        updateTimer?.invalidate()
        updateTimer = nil
    }

    func stopAndWait(timeout: TimeInterval) {
        let done = DispatchSemaphore(value: 0)
        Task { await self.stop(); done.signal() }
        _ = done.wait(timeout: .now() + timeout)
        killLeftovers()
    }

    func killLeftovers() {
        Self.killByExecutable(Self.bundledSupervisorPath())
        Self.killByExecutable(Self.legacySupervisorPath(in: Bundle.main.bundleURL))
        Self.killByExecutable(Self.bundledServerPath())
    }

    static func legacySupervisorPath(in bundle: URL) -> String {
        bundle.appendingPathComponent(
            "Contents/Resources/\(LaunchContract.legacySupervisorScript)").path
    }

    static func relaunchAfterExit(port: Int = 0, background: Bool = false) {
        let path = Bundle.main.bundleURL.path
        guard !path.isEmpty else { return }
        var script = background
            ? "sleep 2; /usr/bin/open -g -a '\''" + path + "'\'' --args --background"
            : "sleep 2; /usr/bin/open -a '\''" + path + "'\''"
        if port > 0 {
            let log = ("~/.jucee/relaunch.log" as NSString).expandingTildeInPath
            script += "; i=0; while [ $i -lt 40 ]; do"
                + " if /usr/bin/nc -z 127.0.0.1 \(port) 2>/dev/null; then"
                + " echo \"$(date '+%F %T') reopened and serving on \(port)\" >> '\''" + log + "'\''; exit 0; fi;"
                + " sleep 0.5; i=$((i+1)); done;"
                + " echo \"$(date '+%F %T') reopened and nothing answered on \(port)\" >> '\''" + log + "'\''"
        }
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/sh")
        task.arguments = ["-c", script]
        do { try task.run() } catch {
            os_log(.error, "could not schedule the relaunch: %{public}@", String(describing: error))
        }
    }

    static func bundleIsLaunchable(_ bundle: URL) -> Bool {
        let exe = bundle.appendingPathComponent("Contents/MacOS").path
        guard let name = Bundle.main.executableURL?.lastPathComponent else { return false }
        let path = exe + "/" + name
        return FileManager.default.isExecutableFile(atPath: path)
    }

    static func supervisorPath(in bundle: URL) -> String {
        let bundled = bundle
            .appendingPathComponent("Contents/Resources/\(LaunchContract.supervisorScript)").path
        return FileManager.default.fileExists(atPath: bundled) ? bundled : ""
    }

    static func bundledSupervisorPath() -> String {
        supervisorPath(in: Bundle.main.bundleURL)
    }

    static func killByExecutable(_ path: String) {
        guard !path.isEmpty else { return }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/ps")
        p.arguments = ["-Ao", "pid=,comm="]
        let pipe = Pipe()
        p.standardOutput = pipe
        guard (try? p.run()) != nil else { return }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        guard let out = String(data: data, encoding: .utf8) else { return }
        var found: [pid_t] = []
        for line in out.split(separator: "\n") {
            let parts = line.split(separator: " ", maxSplits: 1,
                                   omittingEmptySubsequences: true)
            guard parts.count == 2, let pid = pid_t(parts[0]), pid != getpid() else { continue }
            let exe = String(parts[1]).trimmingCharacters(in: .whitespaces)
            guard exe == path else { continue }
            found.append(pid)
        }
        guard !found.isEmpty else { return }
        for pid in found { kill(pid, SIGTERM) }
        let deadline = Date(timeIntervalSinceNow: 2)
        while Date() < deadline {
            if found.allSatisfy({ !Self.isRunning($0) }) { return }
            Thread.sleep(forTimeInterval: 0.1)
        }
        for pid in found where Self.isRunning(pid) { kill(pid, SIGKILL) }
    }

    private static func isRunning(_ pid: pid_t) -> Bool {
        if kill(pid, 0) == 0 { return true }
        return errno != ESRCH
    }

    static func bundledServerPath() -> String {
        let bundled = Bundle.main.bundleURL
            .appendingPathComponent("Contents/Resources/jucee-engine").path
        return FileManager.default.fileExists(atPath: bundled) ? bundled : ""
    }

    func stop() async {
        if state == .stopping { return }
        cancelRestart()
        stopAdoptedWatch()
        restartPolicy.reset()
        guard process != nil || adoptedPID != nil else {
            move(to: .stopped)
            return
        }
        move(to: .stopping)

        if let adopted = adoptedPID {
            kill(adopted, SIGTERM)
            await waitForExit(of: adopted, grace: 30)
            if kill(adopted, 0) == 0 { kill(adopted, SIGKILL) }
            adoptedPID = nil
            finishStop()
            return
        }

        guard let process else { finishStop(); return }
        let pid = process.processIdentifier
        process.terminate()
        let deadline = Date(timeIntervalSinceNow: 30)
        while process.isRunning, Date() < deadline {
            try? await Task.sleep(nanoseconds: 200_000_000)
        }
        if process.isRunning, pid > 0 { kill(pid, SIGKILL) }
        finishStop()
    }

    private func finishStop() {
        launchToken &+= 1
        teardownProcess()
        consoleURL = nil
        move(to: .stopped)
    }

    private func waitForExit(of pid: pid_t, grace: TimeInterval) async {
        let deadline = Date(timeIntervalSinceNow: grace)
        while kill(pid, 0) == 0, Date() < deadline {
            try? await Task.sleep(nanoseconds: 200_000_000)
        }
    }

    private func teardownProcess() {
        stdoutSource?.cancel()
        stdoutSource = nil
        stderrSource?.cancel()
        stderrSource = nil
        logQueue.async {
            try? self.logWriteHandle?.close()
            self.logWriteHandle = nil
            self.logBytesWritten = 0
        }
        process = nil
    }

    @discardableResult
    func adoptRunningServerIfPresent() -> Bool {
        guard state == .stopped, let plan = currentPlan else { return false }
        self.plan = plan
        guard let pid = Self.pidListening(onPort: plan.port) else { return false }
        guard LaunchContract.isDS4Server(commandLine: Self.commandLine(of: pid)) else {
            lastFailure = "port \(plan.port) is held by something that is not jucee-engine."
            return false
        }
        let already = runningServerIsReplaced(port: plan.port)
        if already != false {
            if already == true {
                os_log(.info, "adopted server predates the installed app; restarting it")
            } else {
                os_log(.error, "adopted server did not answer; replacing it")
            }
            kill(pid, SIGTERM)
            Self.whenPortIsFree(plan.port) { [weak self] in
                guard let self, self.state == .stopped else { return }
                self.start()
            }
            return true
        }
        adoptedPID = pid
        consoleURL = plan.consoleURL
        move(to: .running)
        watchAdopted(pid: pid)
        os_log(.info, "adopted jucee-engine pid %{public}d on port %{public}d", pid, plan.port)
        return true
    }

    private func runningServerIsReplaced(port: Int) -> Bool? {
        guard let url = URL(string: "http://127.0.0.1:\(port)/supervisor") else { return nil }
        var request = URLRequest(url: url)
        request.timeoutInterval = 2
        request.cachePolicy = .reloadIgnoringLocalCacheData
        let semaphore = DispatchSemaphore(value: 0)
        var replaced: Bool?
        URLSession.shared.dataTask(with: request) { data, _, _ in
            defer { semaphore.signal() }
            guard let data,
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { return }
            if let flag = object["replaced"] as? Bool, flag {
                replaced = true
                return
            }
            guard let build = (object["build"] as? [String: Any])?["git"] as? String else {
                replaced = object["replaced"] as? Bool
                return
            }
            let buildCommit = LaunchContract.bundleBuildCommit(infoDictionary: Bundle.main.infoDictionary)
            replaced = !LaunchContract.buildIsOurs(reported: build, appVersion: buildCommit)
        }.resume()
        _ = semaphore.wait(timeout: .now() + 3)
        return replaced
    }

    private func prepareLogFile() {
        logQueue.sync {
            let url = Self.logURL
            try? FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            if let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
               let size = attrs[.size] as? NSNumber, size.intValue > Self.logRotateCap {
                let old = url.appendingPathExtension("1")
                try? FileManager.default.removeItem(at: old)
                try? FileManager.default.moveItem(at: url, to: old)
            }
            let stamp = ISO8601DateFormatter().string(from: Date())
            let version = (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String) ?? ""
            let separator = "\n===== Jucee \(version) started \(stamp) =====\n"
            let sepData = Data(separator.utf8)
            if let handle = try? FileHandle(forWritingTo: url) {
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: sepData)
                try? handle.close()
            } else {
                FileManager.default.createFile(atPath: url.path, contents: sepData)
            }
            try? logWriteHandle?.close()
            logWriteHandle = try? FileHandle(forWritingTo: url)
            let end = (try? logWriteHandle?.seekToEnd()) ?? 0
            logBytesWritten = Int(min(end, UInt64(Int.max)))
        }
    }

    private func appendToLog(_ data: Data) {
        logQueue.async { [weak self] in
            guard let self, let handle = self.logWriteHandle else { return }
            if self.logBytesWritten + data.count > Self.logRotateCap {
                try? handle.close()
                let url = Self.logURL
                let old = url.appendingPathExtension("1")
                try? FileManager.default.removeItem(at: old)
                try? FileManager.default.moveItem(at: url, to: old)
                FileManager.default.createFile(atPath: url.path, contents: nil)
                self.logWriteHandle = try? FileHandle(forWritingTo: url)
                self.logBytesWritten = 0
            }
            if let active = self.logWriteHandle {
                try? active.write(contentsOf: data)
                self.logBytesWritten += data.count
            }
        }
    }

    private func startReadingStdout(_ handle: FileHandle) {
        let source = DispatchSource.makeReadSource(fileDescriptor: handle.fileDescriptor,
                                                   queue: DispatchQueue.global(qos: .utility))
        source.setEventHandler { [weak self] in
            guard let self else { return }
            let data = handle.availableData
            guard !data.isEmpty else {
                source.cancel()
                return
            }
            self.appendToLog(data)
        }
        source.setCancelHandler {
            try? handle.close()
        }
        source.resume()
        stdoutSource = source
    }

    private func startReadingStderr(_ handle: FileHandle, token: UInt64) {
        let source = DispatchSource.makeReadSource(fileDescriptor: handle.fileDescriptor,
                                                   queue: DispatchQueue.global(qos: .utility))
        var buffer = Data()
        source.setEventHandler { [weak self] in
            guard let self else { return }
            let data = handle.availableData
            guard !data.isEmpty else {
                source.cancel()
                return
            }
            self.appendToLog(data)
            buffer.append(data)
            while let newline = buffer.firstIndex(of: UInt8(ascii: "\n")) {
                let lineData = buffer[..<newline]
                buffer.removeSubrange(...newline)
                guard let line = String(data: lineData, encoding: .utf8) else { continue }
                self.handleStderrLine(line, token: token)
            }
        }
        source.setCancelHandler {
            try? handle.close()
        }
        source.resume()
        stderrSource = source
    }

    private func handleStderrLine(_ line: String, token: UInt64) {
        if let url = LaunchContract.consoleURL(fromLine: line) {
            DispatchQueue.main.async { [weak self] in
                guard let self, self.launchToken == token, self.process != nil,
                      self.state == .starting || self.state == .running else { return }
                guard ConsoleOpenPolicy.acceptsConsoleLine(existing: self.consoleURL)
                else { return }
                self.consoleURL = url
                self.move(to: .running)
                os_log(.info, "console at %{public}@", "\(url)")
            }
            return
        }
        if LaunchContract.isNoConsoleLine(line) {
            DispatchQueue.main.async { [weak self] in
                guard let self, self.launchToken == token else { return }
                self.lastFailure = "This bundle has no console. Rebuild with `make app`."
            }
            return
        }
        if let message = LaunchContract.serverMessage(fromLine: line) {
            DispatchQueue.main.async { [weak self] in
                guard let self, self.launchToken == token else { return }
                if Self.portTaken(message) {
                    self.portBlocked = true
                    self.cancelRestart()
                    self.lastFailure = message
                } else {
                    self.lastServerMessage = message
                }
            }
        }
    }


    static func portTaken(_ failure: String?) -> Bool {
        guard let failure else { return false }
        return failure.hasPrefix("port ") &&
            (failure.contains(" is taken") || failure.contains(" is held"))
    }

    func clearPortFailure() {
        if let failure = lastFailure, Self.portTaken(failure) { lastFailure = nil }
        portBlocked = false
    }
    static func isPortBound(_ port: Int) -> Bool {
        pidListening(onPort: port) != nil
    }

    private static func whenPortIsFree(_ port: Int, attempts: Int = 20,
                                       then: @escaping () -> Void) {
        if attempts <= 0 || pidListening(onPort: port) == nil {
            then()
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) {
            whenPortIsFree(port, attempts: attempts - 1, then: then)
        }
    }

    private static func pidListening(onPort port: Int) -> pid_t? {
        guard let out = run("/usr/sbin/lsof", ["-ti", "tcp:\(port)", "-sTCP:LISTEN"]) else { return nil }
        return out.split(separator: "\n").first
            .flatMap { pid_t($0.trimmingCharacters(in: .whitespaces)) }
    }

    private static func commandLine(of pid: pid_t) -> String {
        run("/bin/ps", ["-o", "command=", "-p", "\(pid)"]) ?? ""
    }

    private static func run(_ executable: String, _ arguments: [String]) -> String? {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: executable)
        task.arguments = arguments
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = FileHandle.nullDevice
        guard (try? task.run()) != nil else { return nil }
        task.waitUntilExit()
        return String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)
    }
}
