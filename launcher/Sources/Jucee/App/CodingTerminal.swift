import AppKit
import SwiftTerm
import WebKit

final class CodingTerminal {
    private struct Program {
        let url: URL
        let bundled: Bool
    }

    private(set) var view: LocalProcessTerminalView?
    private weak var page: WKWebView?
    private var choosingFolder = false
    private var viewport: NSRect?
    private var exitMonitor: DispatchSourceProcess?
    private var focusOnPlacement = false

    private static var searchPath: [String] {
        let inherited = ProcessInfo.processInfo.environment["PATH", default: ""]
            .split(separator: ":").map(String.init).filter { $0.hasPrefix("/") }
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let standard = [home + "/.local/bin", home + "/.bun/bin", "/opt/homebrew/bin", "/usr/local/bin"]
        return inherited + standard.filter { !inherited.contains($0) }
    }

    private static func isExecutable(_ url: URL) -> Bool {
        let target = url.resolvingSymlinksInPath()
        let values = try? target.resourceValues(forKeys: [.isRegularFileKey])
        return values?.isRegularFile == true && FileManager.default.isExecutableFile(atPath: target.path)
    }

    private static func activeDeveloperDir() -> String? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/xcode-select")
        process.arguments = ["-p"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            return nil
        }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private static var program: Program? {
        let bundled = Bundle.main.resourceURL?.appendingPathComponent("omp/omp")
        let bundledPath = bundled?.resolvingSymlinksInPath().path
        for directory in searchPath {
            let candidate = URL(fileURLWithPath: directory, isDirectory: true).appendingPathComponent("omp")
            if isExecutable(candidate), candidate.resolvingSymlinksInPath().path != bundledPath {
                return Program(url: candidate, bundled: false)
            }
        }
        guard let bundled, isExecutable(bundled) else { return nil }
        return Program(url: bundled, bundled: true)
    }

    static var available: Bool { program != nil }

    func receive(_ body: Any, window: NSWindow, webView: WKWebView) {
        page = webView
        if let command = body as? String {
            switch command {
            case "connect":
                publishState()
            case "open":
                chooseProject(window: window, webView: webView)
            default:
                break
            }
            return
        }
        guard let box = body as? [Double], box.count == 5, box.allSatisfy(\.isFinite),
              box[2] > 0, box[3] > 0, box[4] > 0 else {
            hide()
            return
        }
        let bounds = webView.bounds
        let scale = bounds.width / box[4]
        let rect = NSRect(x: box[0] * scale,
                          y: bounds.height - (box[1] + box[3]) * scale,
                          width: box[2] * scale, height: box[3] * scale)
        viewport = rect.intersection(bounds)
        place()
    }

    func hide() {
        viewport = nil
        place()
    }

    func detach() {
        hide()
        page = nil
        view?.removeFromSuperview()
    }

    func stop() {
        if exitMonitor != nil { view?.terminate() }
    }

    private func place() {
        guard let view else { return }
        guard let viewport, !viewport.isEmpty else {
            view.isHidden = true
            return
        }
        view.frame = viewport
        view.isHidden = false
        if focusOnPlacement, let window = view.window {
            focusOnPlacement = false
            window.makeFirstResponder(view)
        }
    }

    private func publishState() {
        let active = exitMonitor != nil
        ServerLauncher.shared.codingTerminalActive = active
        page?.evaluateJavaScript("window.juceeTerminalState?.(\(active))")
    }

    private func chooseProject(window: NSWindow, webView: WKWebView) {
        guard !choosingFolder, exitMonitor == nil, window.attachedSheet == nil else { return }
        let picker = NSOpenPanel()
        picker.canChooseFiles = false
        picker.canChooseDirectories = true
        picker.prompt = "Open in omp"
        choosingFolder = true
        picker.beginSheetModal(for: window) { [weak self, weak webView, weak window] result in
            guard let self else { return }
            guard result == .OK, let directory = picker.url,
                  let webView, let window, self.page === webView else {
                self.choosingFolder = false
                return
            }
            self.runningModelArguments { [weak self, weak webView, weak window] arguments in
                guard let self else { return }
                self.choosingFolder = false
                guard let webView, let window, self.exitMonitor == nil, self.page === webView else { return }
                do {
                    try self.start(in: directory, webView: webView, sessionArguments: arguments)
                } catch {
                    NSAlert(error: error).beginSheetModal(for: window)
                }
            }
        }
    }

    private func runningModelArguments(_ completion: @escaping ([String]) -> Void) {
        guard let origin = ServerLauncher.shared.consoleURL,
              let url = URL(string: "/v1/models", relativeTo: origin) else {
            completion([])
            return
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 1.0
        request.cachePolicy = .reloadIgnoringLocalCacheData
        URLSession.shared.dataTask(with: request) { data, response, _ in
            let ok = (response as? HTTPURLResponse)?.statusCode == 200
            let arguments = ok ? OmpLaunchPolicy.sessionArguments(fromModelsData: data) : []
            DispatchQueue.main.async {
                completion(arguments)
            }
        }.resume()
    }

    private func start(in directory: URL, webView: WKWebView, sessionArguments: [String]) throws {
        guard let origin = ServerLauncher.shared.consoleURL, let content = webView.superview else { return }
        guard let program = Self.program, let resources = Bundle.main.resourceURL else {
            throw CocoaError(.executableNotLoadable)
        }
        var env = ProcessInfo.processInfo.environment
        var args: [String] = []
        if program.bundled {
            let data = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent(".jucee/omp", isDirectory: true)
            try FileManager.default.createDirectory(at: data, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            for name in ["JUCEE_BASE_URL", "JUCEE_SUPERVISOR_URL", "JUCEE_API_KEY", "PI_PROFILE"] {
                env.removeValue(forKey: name)
            }
            env["PI_CONFIG_DIR"] = ".jucee/omp"
            env["PI_CODING_AGENT_DIR"] = data.path
            env["PI_NATIVES_DIR"] = data.appendingPathComponent("natives").path
            env["OMP_PROFILE"] = ""
            let extensionFile = resources.appendingPathComponent("clients/jucee-models.ts")
            args = ["--offline", "--no-extensions", "--extension", extensionFile.path,
                    "--approval-mode", "always-ask", "--models", "jucee/*"]
            let pathEntries = (env["PATH"] ?? "").split(separator: ":").map(String.init)
            let ompFlags = FirstRunPolicy.bundledOmpFlags(
                developerDir: Self.activeDeveloperDir(),
                pathEntries: pathEntries,
                isExecutable: { Self.isExecutable(URL(fileURLWithPath: $0)) }
            )
            if ompFlags.disablePython, env["PI_PY"] == nil {
                env["PI_PY"] = "0"
            }
            if ompFlags.disableLSP {
                args.append("--no-lsp")
            }
        } else {
            env["PATH"] = Self.searchPath.joined(separator: ":")
            let home = FileManager.default.homeDirectoryForCurrentUser.path
            let agentDir = env["PI_CODING_AGENT_DIR"].flatMap { $0.isEmpty ? nil : $0 } ?? (home + "/.omp/agent")
            let userExtension = URL(fileURLWithPath: agentDir, isDirectory: true)
                .appendingPathComponent("extensions/jucee-models.ts")
            let bundledExtension = resources.appendingPathComponent("clients/jucee-models.ts")
            if !FileManager.default.fileExists(atPath: userExtension.path),
               FileManager.default.fileExists(atPath: bundledExtension.path) {
                args = ["--extension", bundledExtension.path]
            }
        }
        args.append(contentsOf: sessionArguments)
        if program.bundled || (env["JUCEE_ORIGIN"] == nil && env["JUCEE_SUPERVISOR_URL"] == nil) {
            env["JUCEE_ORIGIN"] = origin.absoluteString
        }
        env["TERM"] = "xterm-256color"
        env["COLORTERM"] = "truecolor"
        env["TERM_PROGRAM"] = "Jucee"
        let terminal = LocalProcessTerminalView(frame: viewport ?? content.bounds)
        view?.removeFromSuperview()
        view = terminal
        content.addSubview(terminal)
        place()
        terminal.startProcess(executable: program.url.path,
                              args: args,
                              environment: env.map { "\($0.key)=\($0.value)" },
                              currentDirectory: directory.path)
        let pid = terminal.process.shellPid
        guard pid > 0 else {
            terminal.removeFromSuperview()
            view = nil
            throw CocoaError(.executableNotLoadable)
        }
        let monitor = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .main)
        monitor.setEventHandler { [weak self, weak terminal] in
            guard let self, let terminal, self.view === terminal else { return }
            _ = waitpid(pid, nil, WNOHANG)
            self.exitMonitor?.cancel()
            self.exitMonitor = nil
            self.focusOnPlacement = false
            self.hide()
            terminal.removeFromSuperview()
            self.view = nil
            self.publishState()
        }
        exitMonitor = monitor
        focusOnPlacement = true
        monitor.activate()
        publishState()
    }

}
