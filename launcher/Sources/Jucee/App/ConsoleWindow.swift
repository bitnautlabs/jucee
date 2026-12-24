import AppKit
import Darwin
import OSLog
import WebKit

final class ConsoleWindow: NSObject {
    static let shared = ConsoleWindow()

    private var window: NSWindow?
    private var webView: WKWebView?
    private var titleObservation: NSKeyValueObservation?
    private let codingTerminal = CodingTerminal()
    private let backgroundCloser = WindowBackgroundCloser()
    private var inSetup = false
    private var terminating = false
    private var savedConsoleFrame: NSRect?
    private var restoreFrameAfterFullScreen = false
    private var ownLANHosts: Set<String> = []

    private static let frameName = "Console Window"
    private static let zoomKey = "ConsolePageZoom"
    static let defaultZoom: CGFloat = 1.5
    private static let setupZoom: CGFloat = 1.35
    private static let setupWindowSize = NSSize(width: 760, height: 580)
    private static let wideLayoutWidth: CGFloat = 1024
    private static let zoomSteps: [CGFloat] = [0.5, 0.67, 0.75, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]

    static let airDropHandler = "juceeAirDrop"
    static let thunderboltHandler = "juceeThunderbolt"
    static let systemSettingsHandler = "juceeSystemSettings"
    static let terminalHandler = "juceeTerminal"
    static let setupHandler = "juceeSetup"
    private static let ownHosts = ["127.0.0.1", "localhost", "::1"]
    static var appArchive: URL? {
        guard let url = Bundle.main.resourceURL?.appendingPathComponent("app/Jucee.app.zip"),
              FileManager.default.fileExists(atPath: url.path) else { return nil }
        return url
    }

    static var canAirDrop: Bool {
        appArchive != nil || Bundle.main.bundleURL.pathExtension == "app"
    }

    private static func packBundleForAirDrop(completion: @escaping (URL?) -> Void) {
        if let archive = appArchive {
            completion(archive)
            return
        }
        let bundleURL = Bundle.main.bundleURL
        guard bundleURL.pathExtension == "app" else {
            completion(nil)
            return
        }
        DispatchQueue.global(qos: .userInitiated).async {
            let outURL = FileManager.default.temporaryDirectory
                .appendingPathComponent("Jucee-AirDrop")
                .appendingPathComponent("Jucee.app.zip")
            try? FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let tmpURL = outURL.deletingLastPathComponent().appendingPathComponent("Jucee.app.zip.tmp")
            try? FileManager.default.removeItem(at: tmpURL)
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
            p.arguments = ["-c", "-k", "--sequesterRsrc", "--keepParent", bundleURL.path, tmpURL.path]
            do {
                try p.run()
                p.waitUntilExit()
                guard p.terminationStatus == 0 else {
                    try? FileManager.default.removeItem(at: tmpURL)
                    DispatchQueue.main.async { completion(nil) }
                    return
                }
                try? FileManager.default.removeItem(at: outURL)
                try FileManager.default.moveItem(at: tmpURL, to: outURL)
                DispatchQueue.main.async { completion(outURL) }
            } catch {
                try? FileManager.default.removeItem(at: tmpURL)
                DispatchQueue.main.async { completion(nil) }
            }
        }
    }

    private override init() {
        super.init()
    }

    var isOpen: Bool { window != nil }

    var isClosingForBackground: Bool { backgroundCloser.isClosing }

    var alertWindow: NSWindow? { window }

    func closeForBackground(afterAlertSheet: Bool = false) {
        guard let window else { return }
        backgroundCloser.requestClose(window: window, afterAlertSheet: afterAlertSheet) { [weak self] shouldContinue, done in
            guard let self else {
                done(false)
                return
            }
            self.confirmLeaving(shouldContinue: shouldContinue, done)
        }
    }

    func openSetup(_ url: URL) {
        guard var parts = URLComponents(url: url, resolvingAgainstBaseURL: false) else {
            show(url)
            return
        }
        let asked = (parts.queryItems ?? []).filter { $0.name != "setup" }
        parts.queryItems = asked + [URLQueryItem(name: "setup", value: "1")]
        show(parts.url ?? url)
    }

    func show(_ url: URL) {
        backgroundCloser.cancelPendingClose()
        NSApp.setActivationPolicy(.regular)
        let startsInSetup = Self.isSetupURL(url)
        if let window {
            if window.isMiniaturized { window.deminiaturize(nil) }
            if startsInSetup, let webView {
                if Self.isOwnConsole(host: webView.url?.host, port: webView.url?.port), !webView.isLoading {
                    webView.evaluateJavaScript("typeof window.__ds4openSetup === 'function' ? (window.__ds4openSetup(), true) : false") { [weak webView] result, _ in
                        if (result as? Bool) != true {
                            webView?.load(URLRequest(url: url))
                        }
                    }
                } else {
                    webView.load(URLRequest(url: url))
                }
            }
            window.orderFrontRegardless()
            window.makeKeyAndOrderFront(nil)
            NSApp.activate()
            return
        }

        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .default()
        configuration.userContentController.add(self, name: Self.setupHandler)
        configuration.userContentController.addUserScript(WKUserScript(
            source: "window.juceeSetupWindow = true; if (['127.0.0.1','localhost','::1','[::1]'].includes(location.hostname) && /(?:^|[?&])setup=1(?:&|$)/.test(location.search)) { document.documentElement.classList.add('in-setup', 'in-setup-window'); }",
            injectionTime: .atDocumentStart, forMainFrameOnly: true))
        if CodingTerminal.available {
            configuration.userContentController.add(self, name: Self.terminalHandler)
        }
        if Self.canAirDrop {
            configuration.userContentController.add(self, name: Self.airDropHandler)
            configuration.userContentController.addUserScript(WKUserScript(
                source: "window.juceeAirDrop = true;", injectionTime: .atDocumentStart, forMainFrameOnly: true))
            os_log(.info, "console window can send Jucee by AirDrop")
        }
        if ThunderboltSetup.shared.available {
            configuration.userContentController.add(self, name: Self.thunderboltHandler)
            configuration.userContentController.addUserScript(WKUserScript(
                source: "window.juceeThunderbolt = \(Self.thunderboltStateJSON());",
                injectionTime: .atDocumentStart, forMainFrameOnly: true))
        }
        configuration.userContentController.add(self, name: Self.systemSettingsHandler)
        configuration.userContentController.addUserScript(WKUserScript(
            source: "window.juceeSystemSettings = { localNetwork: true, firewall: \(ThunderboltSetup.shared.available ? "true" : "false") };",
            injectionTime: .atDocumentStart, forMainFrameOnly: true))
        let webView = WKWebView(frame: .zero, configuration: configuration)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.allowsBackForwardNavigationGestures = true
        webView.allowsMagnification = true
        webView.pageZoom = Self.defaultZoom

        let initialSize = startsInSetup ? Self.setupWindowSize : Self.defaultConsoleContentSize(on: NSScreen.main)
        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: initialSize),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false)
        window.isReleasedWhenClosed = false
        window.title = "Jucee"
        window.minSize = NSSize(width: 480, height: 360)
        let content = NSView(frame: .zero)
        webView.autoresizingMask = [.width, .height]
        webView.frame = content.bounds
        content.addSubview(webView)
        if let terminal = codingTerminal.view {
            content.addSubview(terminal)
        }
        window.contentView = content
        window.delegate = self
        window.tabbingMode = .disallowed
        window.center()
        inSetup = startsInSetup
        savedConsoleFrame = nil
        restoreFrameAfterFullScreen = false
        if !startsInSetup {
            window.setFrameAutosaveName(Self.frameName)
            window.setFrameUsingName(Self.frameName)
        }

        titleObservation = webView.observe(\.title, options: [.new]) { [weak window] view, _ in
            if let title = view.title, !title.isEmpty { window?.title = title }
        }

        self.window = window
        self.webView = webView
        applyZoom()
        refreshOwnLANHosts()
        webView.load(URLRequest(url: ownConsoleRewrite(for: url) ?? url))
        window.orderFrontRegardless()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate()
        os_log(.info, "console window opened at %{public}@", "\(url)")
    }

    private func confirmLeaving(shouldContinue: (() -> Bool)? = nil, _ then: @escaping (Bool) -> Void) {
        guard let webView, let window, webView.url != nil else { then(true); return }
        let ask = "!window.dispatchEvent(new Event('beforeunload', {cancelable: true}))"
        webView.evaluateJavaScript(ask) { [weak self, weak window] result, _ in
            guard let self, let window, self.window === window else { then(false); return }
            if let shouldContinue, !shouldContinue() { then(false); return }
            guard (result as? Bool) == true else { then(true); return }
            if window.isMiniaturized { window.deminiaturize(nil) }
            window.makeKeyAndOrderFront(nil)
            let alert = NSAlert()
            alert.messageText = "Leave this page?"
            alert.informativeText = "Changes made on it are not saved."
            alert.addButton(withTitle: "Leave Page")
            alert.addButton(withTitle: "Stay")
            alert.beginSheetModal(for: window) { [weak self, weak window] response in
                guard let self, let window, self.window === window,
                      (shouldContinue?() ?? true) else {
                    then(false)
                    return
                }
                then(response == .alertFirstButtonReturn)
            }
        }
    }

    @objc func reloadPage(_ sender: Any?) {
        webView?.reload()
    }

    func stopCodingTerminal() {
        codingTerminal.stop()
    }

    func noteTerminating() {
        terminating = true
    }

    static func writeUpdateReopenMarker(tag: String, home: URL = ServerLauncher.homeDirectory) {
        let data = Data(tag.utf8)
        guard !data.isEmpty, data.count <= 64,
              !tag.contains("/"), !tag.contains("\n"), !tag.contains("\r"), !data.contains(0) else {
            return
        }
        let dir = home.appendingPathComponent(".jucee/updates", isDirectory: true)
        let marker = dir.appendingPathComponent("Jucee.app.reopen")
        do {
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try data.write(to: marker, options: .atomic)
        } catch {
            os_log(.error, "could not write update reopen marker: %{public}@", "\(error)")
        }
    }

    private static func isOwnConsole(host: String?, port: Int?) -> Bool {
        guard let host, ownHosts.contains(host),
              let served = ServerLauncher.shared.consoleURL?.port else { return false }
        return port == served
    }

    private static func localInterfaceHosts() -> Set<String> {
        var hosts: Set<String> = []
        let hostName = ProcessInfo.processInfo.hostName.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "."))
        if !hostName.isEmpty { hosts.insert(hostName) }
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return hosts }
        defer { freeifaddrs(first) }
        var cur: UnsafeMutablePointer<ifaddrs>? = first
        while let node = cur {
            cur = node.pointee.ifa_next
            guard let addr = node.pointee.ifa_addr else { continue }
            let family = Int32(addr.pointee.sa_family)
            guard family == AF_INET || family == AF_INET6 else { continue }
            var buf = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            if getnameinfo(addr, socklen_t(addr.pointee.sa_len), &buf, socklen_t(buf.count), nil, 0, NI_NUMERICHOST) == 0 {
                let raw = String(cString: buf).lowercased()
                let ip = raw.split(separator: "%", maxSplits: 1).first.map(String.init) ?? raw
                if !ip.isEmpty { hosts.insert(ip) }
            }
        }
        return hosts
    }

    private func allOwnLANHosts() -> Set<String> {
        ownLANHosts.union(Self.localInterfaceHosts())
    }

    private func ownConsoleRewrite(for url: URL) -> URL? {
        guard let ownPort = ServerLauncher.shared.consoleURL?.port else { return nil }
        return ConsoleOpenPolicy.loopbackRewrite(for: url, ownPort: ownPort, ownHosts: allOwnLANHosts())
    }

    private func refreshOwnLANHosts() {
        guard let ownURL = ServerLauncher.shared.consoleURL,
              let peersURL = URL(string: "peers", relativeTo: ownURL) else { return }
        URLSession.shared.dataTask(with: peersURL) { [weak self] data, _, _ in
            guard let data,
                  let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let list = root["peers"] as? [[String: Any]] else { return }
            var found: Set<String> = []
            for p in list where (p["self"] as? Bool) == true {
                if let h = p["host"] as? String, !h.isEmpty { found.insert(h.lowercased()) }
                if let addrs = p["addresses"] as? [String] {
                    for a in addrs where !a.isEmpty { found.insert(a.lowercased()) }
                }
                if let probe = p["probe"] as? [String: Any],
                   let sup = probe["supervisor"] as? [String: Any],
                   let apiHost = sup["apiHost"] as? String, !apiHost.isEmpty {
                    found.insert(apiHost.lowercased())
                }
            }
            guard !found.isEmpty else { return }
            DispatchQueue.main.async {
                guard let self else { return }
                self.ownLANHosts.formUnion(found)
                if let webView = self.webView, let current = webView.url,
                   let local = self.ownConsoleRewrite(for: current) {
                    webView.load(URLRequest(url: local))
                }
            }
        }.resume()
    }

    private static func pageIs(_ webView: WKWebView, host: String, port: Int) -> Bool {
        guard let url = webView.url, url.scheme == "http", let shown = url.host else { return false }
        return shown.lowercased() == host.lowercased() && url.port == port
    }

    private static func autoLoginPeer(host: String, port: Int, completion: @escaping (String?) -> Void) {
        guard let ownURL = ServerLauncher.shared.consoleURL,
              let peersURL = URL(string: "peers", relativeTo: ownURL),
              let linkURL = URL(string: "cluster/login-link", relativeTo: ownURL) else {
            DispatchQueue.main.async { completion(nil) }
            return
        }
        let target = host.lowercased()
        URLSession.shared.dataTask(with: peersURL) { data, _, _ in
            var trusted = false
            if let data,
               let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let list = root["peers"] as? [[String: Any]] {
                for p in list where (p["member"] as? Bool) == true && (p["self"] as? Bool) != true
                    && (p["offline"] as? Bool) != true && (p["port"] as? Int) == port {
                    var names: [String] = []
                    if let h = p["host"] as? String { names.append(h.lowercased()) }
                    if let addrs = p["addresses"] as? [String] { names.append(contentsOf: addrs.map { $0.lowercased() }) }
                    if let probe = p["probe"] as? [String: Any],
                       let sup = probe["supervisor"] as? [String: Any] {
                        if let apiHost = sup["apiHost"] as? String { names.append(apiHost.lowercased()) }
                        if let clusterHost = sup["clusterHost"] as? String {
                            names.append(clusterHost.lowercased())
                            names.append(clusterHost.lowercased() + ".local")
                        }
                        if let h = sup["host"] as? [String: Any],
                           let ifaces = h["interfaces"] as? [[String: Any]] {
                            for iface in ifaces {
                                if let ip = iface["ipv4"] as? String { names.append(ip.lowercased()) }
                            }
                        }
                    }
                    if names.contains(target) { trusted = true; break }
                }
            }
            guard trusted else {
                DispatchQueue.main.async { completion(nil) }
                return
            }
            URLSession.shared.dataTask(with: linkURL) { linkData, _, _ in
                var link: String?
                if let linkData,
                   let obj = try? JSONSerialization.jsonObject(with: linkData) as? [String: Any],
                   let tok = obj["link"] as? String, !tok.isEmpty {
                    link = tok
                }
                DispatchQueue.main.async { completion(link) }
            }.resume()
        }.resume()
    }

    private static func thunderboltStateJSON() -> String {
        let tb = ThunderboltSetup.shared
        let obj: [String: Any] = [
            "needed": tb.needed,
            "checked": tb.checked,
            "applying": tb.applying,
            "error": tb.lastError,
        ]
        guard let data = try? JSONSerialization.data(withJSONObject: obj),
              let text = String(data: data, encoding: .utf8) else {
            return "{ needed: \(tb.needed), checked: \(tb.checked), applying: \(tb.applying), error: \"\" }"
        }
        return text
    }

    func thunderboltChanged(needed: Bool) {
        guard ThunderboltSetup.shared.available, let webView,
              Self.isOwnConsole(host: webView.url?.host, port: webView.url?.port) else { return }
        let json = Self.thunderboltStateJSON()
        webView.evaluateJavaScript("window.juceeThunderboltChanged && window.juceeThunderboltChanged(\(json))")
    }

    @objc func goBackPage(_ sender: Any?) { webView?.goBack() }
    @objc func goForwardPage(_ sender: Any?) { webView?.goForward() }

    @objc func actualSizePage(_ sender: Any?) {
        UserDefaults.standard.removeObject(forKey: Self.zoomKey)
        applyZoom()
    }

    @objc func zoomInPage(_ sender: Any?) {
        guard let current = webView?.pageZoom else { return }
        setZoom(Self.zoomSteps.first { $0 > current + 0.001 } ?? Self.zoomSteps.last!)
    }

    @objc func zoomOutPage(_ sender: Any?) {
        guard let current = webView?.pageZoom else { return }
        setZoom(Self.zoomSteps.last { $0 < current - 0.001 } ?? Self.zoomSteps.first!)
    }

    private func setZoom(_ zoom: CGFloat) {
        webView?.pageZoom = zoom
        UserDefaults.standard.set(Double(zoom), forKey: Self.zoomKey)
    }

    private static func isSetupURL(_ url: URL) -> Bool {
        URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems?.contains {
            $0.name == "setup" && $0.value == "1"
        } ?? false
    }

    private static func defaultConsoleContentSize(on screen: NSScreen?) -> NSSize {
        let visible = (screen ?? NSScreen.main)?.visibleFrame.size ?? NSSize(width: 1440, height: 900)
        return NSSize(
            width: min(1600, (visible.width * 0.9).rounded()),
            height: min(1050, (visible.height * 0.9).rounded())
        )
    }

    private static func centeredFrame(forContentSize contentSize: NSSize, window: NSWindow) -> NSRect {
        let visible = (window.screen ?? NSScreen.main)?.visibleFrame
            ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let clamped = NSSize(
            width: min(contentSize.width, visible.width),
            height: min(contentSize.height, visible.height)
        )
        let frame = window.frameRect(forContentRect: NSRect(origin: .zero, size: clamped))
        let x = visible.origin.x + ((visible.width - frame.width) / 2).rounded()
        let y = visible.origin.y + ((visible.height - frame.height) / 2).rounded()
        return NSRect(origin: NSPoint(x: x, y: y), size: frame.size)
    }

    private func restoreConsoleFrame(_ window: NSWindow) {
        if let saved = savedConsoleFrame {
            savedConsoleFrame = nil
            window.setFrame(saved, display: true, animate: true)
        } else if !window.setFrameUsingName(Self.frameName) {
            let size = Self.defaultConsoleContentSize(on: window.screen)
            let target = Self.centeredFrame(forContentSize: size, window: window)
            window.setFrame(target, display: true, animate: true)
        }
        window.setFrameAutosaveName(Self.frameName)
    }

    private func setSetupMode(_ active: Bool) {
        guard let window, active != inSetup else { return }
        inSetup = active
        if active {
            restoreFrameAfterFullScreen = false
            if !window.styleMask.contains(.fullScreen) {
                savedConsoleFrame = window.frame
                window.setFrameAutosaveName("")
                let target = Self.centeredFrame(forContentSize: Self.setupWindowSize, window: window)
                window.setFrame(target, display: true, animate: true)
            }
            applyZoom()
            return
        }
        if window.styleMask.contains(.fullScreen) {
            restoreFrameAfterFullScreen = true
        } else {
            restoreFrameAfterFullScreen = false
            restoreConsoleFrame(window)
        }
        applyZoom()
    }

    private func applyZoom() {
        guard let webView else { return }
        if inSetup {
            if abs(webView.pageZoom - Self.setupZoom) > 0.001 { webView.pageZoom = Self.setupZoom }
            return
        }
        let chosen = UserDefaults.standard.double(forKey: Self.zoomKey)
        if chosen > 0 { webView.pageZoom = chosen; return }
        let width = window?.contentView?.bounds.width ?? webView.bounds.width
        guard width > 0 else { return }
        let fitted = min(Self.defaultZoom, max(1.0, width / Self.wideLayoutWidth))
        let rounded = (fitted * 100).rounded(.down) / 100
        if abs(webView.pageZoom - rounded) > 0.001 { webView.pageZoom = rounded }
    }
}

extension ConsoleWindow: NSMenuItemValidation {
    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        guard let webView else { return false }
        switch item.action {
        case #selector(goBackPage(_:)): return webView.canGoBack
        case #selector(goForwardPage(_:)): return webView.canGoForward
        case #selector(actualSizePage(_:)): return UserDefaults.standard.double(forKey: Self.zoomKey) > 0
        default: return true
        }
    }
}

extension ConsoleWindow: NSWindowDelegate {
    func windowDidResize(_ notification: Notification) {
        applyZoom()
    }

    func windowDidExitFullScreen(_ notification: Notification) {
        guard restoreFrameAfterFullScreen, !inSetup, let window else { return }
        restoreFrameAfterFullScreen = false
        restoreConsoleFrame(window)
        applyZoom()
    }

    func windowWillBeginSheet(_ notification: Notification) {
        guard let sender = notification.object as? NSWindow, sender === window else { return }
        backgroundCloser.noteSheetWillBegin(for: sender)
    }

    func windowDidEndSheet(_ notification: Notification) {
        guard let sender = notification.object as? NSWindow, sender === window else { return }
        backgroundCloser.noteSheetDidEnd(for: sender)
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        guard webView?.url != nil else { return true }
        confirmLeaving { leave in
            if leave { sender.close() }
        }
        return false
    }

    func windowWillClose(_ notification: Notification) {
        if let sender = notification.object as? NSWindow, sender !== window { return }
        backgroundCloser.reset()
        if inSetup && !terminating {
            FirstRun.shared.markCompleted()
        }
        titleObservation = nil
        inSetup = false
        savedConsoleFrame = nil
        restoreFrameAfterFullScreen = false
        codingTerminal.detach()
        webView?.stopLoading()
        window?.setFrameAutosaveName("")
        let closing = window
        closing?.delegate = nil
        window = nil
        webView = nil
        NSApp.setActivationPolicy(.accessory)
        DispatchQueue.main.async { _ = closing }
        os_log(.info, "console window closed")
    }
}

extension ConsoleWindow: WKNavigationDelegate {
    func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) {
        codingTerminal.hide()
    }

    func webView(_ webView: WKWebView, didCommit navigation: WKNavigation!) {
        guard let url = webView.url else { return }
        let isOwnSetup = Self.isOwnConsole(host: url.host, port: url.port) && Self.isSetupURL(url)
        if isOwnSetup {
            setSetupMode(true)
        } else if inSetup {
            setSetupMode(false)
        }
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        if let url = webView.url, let local = ownConsoleRewrite(for: url) {
            webView.load(URLRequest(url: local))
            return
        }
        refreshOwnLANHosts()
        thunderboltChanged(needed: ThunderboltSetup.shared.needed)
    }

    func webView(_ webView: WKWebView,
                 decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if action.shouldPerformDownload {
            decisionHandler(.download)
            return
        }
        guard let url = action.request.url else {
            decisionHandler(.cancel)
            return
        }
        if let frame = action.targetFrame, !frame.isMainFrame {
            decisionHandler(.allow)
            return
        }
        switch ConsoleOpenPolicy.destination(for: url) {
        case .browser:
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
        case .window:
            if let local = ownConsoleRewrite(for: url) {
                if action.targetFrame == nil {
                    decisionHandler(.cancel)
                    webView.load(URLRequest(url: local))
                    return
                }
                confirmLeaving { ok in
                    decisionHandler(.cancel)
                    if ok { webView.load(URLRequest(url: local)) }
                }
                return
            }
            if action.targetFrame == nil {
                decisionHandler(.cancel)
                webView.load(action.request)
                return
            }
            if action.navigationType != .reload,
               let current = webView.url, Self.sameDocument(url, current) {
                decisionHandler(.allow)
                return
            }
            confirmLeaving { decisionHandler($0 ? .allow : .cancel) }
        }
    }

    private static func sameDocument(_ a: URL, _ b: URL) -> Bool {
        guard a.fragment != nil else { return false }
        var x = URLComponents(url: a, resolvingAgainstBaseURL: false)
        var y = URLComponents(url: b, resolvingAgainstBaseURL: false)
        x?.fragment = nil
        y?.fragment = nil
        return x?.url == y?.url
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!,
                 withError error: Error) {
        let e = error as NSError
        guard e.domain == NSURLErrorDomain, e.code != NSURLErrorCancelled else { return }
        os_log(.error, "console page failed: %{public}@", e.localizedDescription)
        guard let window else { return }
        let alert = NSAlert()
        let host = (e.userInfo[NSURLErrorFailingURLErrorKey] as? URL)
            .flatMap { u in u.host.map { h in u.port.map { "\(h):\($0)" } ?? h } }
        alert.messageText = host.map { "\($0) did not answer" } ?? "The page did not load"
        alert.informativeText = e.localizedDescription
        alert.beginSheetModal(for: window)
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        os_log(.error, "console page process ended; loading it again")
        webView.reload()
    }

    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction,
                 didBecome download: WKDownload) {
        download.delegate = self
    }

    func webView(_ webView: WKWebView, navigationResponse: WKNavigationResponse,
                 didBecome download: WKDownload) {
        download.delegate = self
    }
}

extension ConsoleWindow: WKDownloadDelegate {
    func download(_ download: WKDownload, decideDestinationUsing response: URLResponse,
                  suggestedFilename: String,
                  completionHandler: @escaping (URL?) -> Void) {
        guard let window else { completionHandler(nil); return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.directoryURL = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask).first
        panel.beginSheetModal(for: window) { response in
            guard response == .OK, let url = panel.url else { completionHandler(nil); return }
            if FileManager.default.fileExists(atPath: url.path) {
                try? FileManager.default.trashItem(at: url, resultingItemURL: nil)
            }
            completionHandler(url)
        }
    }

    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        os_log(.error, "console download failed: %{public}@", error.localizedDescription)
        guard let window else { return }
        let alert = NSAlert(error: error)
        alert.beginSheetModal(for: window)
    }
}

extension ConsoleWindow: WKUIDelegate {
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = action.request.url {
            switch ConsoleOpenPolicy.destination(for: url) {
            case .browser: NSWorkspace.shared.open(url)
            case .window: webView.load(action.request)
            }
        }
        return nil
    }

    private func panel(_ message: String, from frame: WKFrameInfo) -> NSAlert {
        let alert = NSAlert()
        let host = frame.request.url.flatMap { u in u.host.map { h in u.port.map { "\(h):\($0)" } ?? h } }
        alert.messageText = host.map { "\($0) says" } ?? "This page says"
        alert.informativeText = message
        return alert
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        guard let window else { completionHandler(); return }
        panel(message, from: frame).beginSheetModal(for: window) { _ in completionHandler() }
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping (Bool) -> Void) {
        guard let window else { completionHandler(false); return }
        let alert = panel(message, from: frame)
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { completionHandler($0 == .alertFirstButtonReturn) }
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String,
                 defaultText: String?, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping (String?) -> Void) {
        guard let window else { completionHandler(nil); return }
        let alert = panel(prompt, from: frame)
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        field.stringValue = defaultText ?? ""
        alert.accessoryView = field
        alert.window.initialFirstResponder = field
        alert.beginSheetModal(for: window) {
            completionHandler($0 == .alertFirstButtonReturn ? field.stringValue : nil)
        }
    }
}

extension ConsoleWindow: WKScriptMessageHandler {
    func userContentController(_ userContentController: WKUserContentController,
                               didReceive message: WKScriptMessage) {
        let host = message.frameInfo.securityOrigin.host
        guard message.frameInfo.isMainFrame else { return }
        if message.name == Self.setupHandler,
           let body = message.body as? String,
           let webView, message.webView === webView {
            if body == "home", let url = ServerLauncher.shared.consoleURL {
                webView.load(URLRequest(url: url))
                return
            }
            if body == "autologin" {
                let origin = message.frameInfo.securityOrigin
                let pageHost = origin.host
                let pagePort = origin.port
                guard origin.protocol == "http", !pageHost.isEmpty, pagePort > 0,
                      Self.pageIs(webView, host: pageHost, port: pagePort) else { return }
                Self.autoLoginPeer(host: pageHost, port: pagePort) { link in
                    guard Self.pageIs(webView, host: pageHost, port: pagePort) else { return }
                    let escaped = (link ?? "").replacingOccurrences(of: "\\", with: "\\\\")
                        .replacingOccurrences(of: "\"", with: "\\\"")
                    webView.evaluateJavaScript("window.__juceeAutoLogin && window.__juceeAutoLogin(\"\(escaped)\")")
                }
                return
            }
        }
        guard Self.ownHosts.contains(host) else { return }
        if message.name == Self.setupHandler {
            let origin = message.frameInfo.securityOrigin
            guard origin.protocol == "http", Self.isOwnConsole(host: host, port: origin.port),
                  let webView, message.webView === webView,
                  let body = message.body as? String else { return }
            if body == "open" { setSetupMode(true) }
            else if body == "close" {
                FirstRun.shared.markCompleted()
                setSetupMode(false)
            } else if body.hasPrefix("update:") {
                Self.writeUpdateReopenMarker(tag: String(body.dropFirst(7)))
            }
            return
        }
        if message.name == Self.terminalHandler {
            let origin = message.frameInfo.securityOrigin
            guard origin.protocol == "http", Self.isOwnConsole(host: host, port: origin.port),
                  let window, let webView, message.webView === webView else { return }
            codingTerminal.receive(message.body, window: window, webView: webView)
            return
        }
        if message.name == Self.thunderboltHandler {
            let origin = message.frameInfo.securityOrigin
            guard message.body as? String == "setup",
                  Self.isOwnConsole(host: origin.host, port: origin.port) else { return }
            ThunderboltSetup.shared.setUpFromPage()
            return
        }
        if message.name == Self.systemSettingsHandler {
            let origin = message.frameInfo.securityOrigin
            guard origin.protocol == "http",
                  Self.isOwnConsole(host: origin.host, port: origin.port),
                  let action = message.body as? String else { return }
            if action == "localNetwork" {
                let primary = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension?privacy-localnetwork")
                let fallback = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_LocalNetwork")
                if let url = primary, NSWorkspace.shared.open(url) { return }
                if let url = fallback { NSWorkspace.shared.open(url) }
            } else if action == "firewall" {
                if ThunderboltSetup.shared.available {
                    ThunderboltSetup.shared.allowFirewall()
                } else if let url = URL(string: "x-apple.systempreferences:com.apple.Network-Settings.extension") {
                    NSWorkspace.shared.open(url)
                }
            } else if action == "openFirewall",
                      let url = URL(string: "x-apple.systempreferences:com.apple.Network-Settings.extension") {
                NSWorkspace.shared.open(url)
            }
            return
        }
        guard message.name == Self.airDropHandler,
              message.body as? String == "send", Self.canAirDrop else { return }
        Self.packBundleForAirDrop { archive in
            guard let archive,
                  let service = NSSharingService(named: .sendViaAirDrop),
                  service.canPerform(withItems: [archive]) else {
                os_log(.error, "AirDrop cannot send Jucee from this Mac")
                return
            }
            service.perform(withItems: [archive])
        }
    }
}
