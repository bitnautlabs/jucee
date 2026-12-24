import Foundation

enum LaunchContract {
    static let serverOverrideEnv = "DS4_SERVER"
    static let portOverrideEnv = "DS4_PORT"

    static let defaultPort = 47291
    static let legacyPort = 8000

    static let messagePrefixes = [
        "jucee-supervisor: ",
        "jucee-engine: ",
        "ds4-server: ",
    ]

    static let consoleLinePrefix = messagePrefixes[0] + "console "
    static let consoleLinePrefixes = messagePrefixes.map { $0 + "console " }

    static let noConsoleLine = messagePrefixes[0] + "no console found"
    static let noConsoleLines = messagePrefixes.map { $0 + "no console found" }

    struct Plan: Equatable {
        var serverURL: URL
        var consoleDir: URL?
        var downloaderURL: URL?
        var engineDir: URL?
        var appBundleURL: URL?
        var installRoot: URL?
        var modelsDir: URL
        var port: Int
        var isOverride: Bool

        var arguments: [String] {
            var args = ["--supervise", "--allow-control", "--host", "0.0.0.0",
                        "--cors",
                        "--models-dir", modelsDir.path]
            if let engineDir {
                args += ["--chdir", engineDir.path]
            }
            if let consoleDir {
                args += ["--dashboard-dir", consoleDir.path]
            }
            if let downloaderURL {
                args += ["--downloader", downloaderURL.path]
            }
            if let appBundleURL {
                args += ["--app-bundle", appBundleURL.path]
            }
            if let installRoot {
                args += ["--install-root", installRoot.path]
            }
            args += ["--port", String(port)]
            return args
        }

        var consoleURL: URL {
            URL(string: "http://127.0.0.1:\(port)/")!
        }
    }

    static func plan(resourceURL: URL?, env: [String: String],
                     homeDirectory: URL, storedPort: Int? = nil) -> Plan? {
        let override = env[serverOverrideEnv]
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .flatMap { $0.isEmpty ? nil : $0 }

        let serverURL: URL
        var isOverride = false
        if let override {
            if override == "~" || override.hasPrefix("~/") {
                let rest = String(override.dropFirst(override == "~" ? 1 : 2))
                serverURL = rest.isEmpty
                    ? homeDirectory
                    : homeDirectory.appendingPathComponent(rest)
            } else {
                serverURL = URL(fileURLWithPath: override)
            }
            isOverride = true
        } else if let resourceURL {
            let script = resourceURL.appendingPathComponent(Self.supervisorScript)
            if FileManager.default.fileExists(atPath: script.path) {
                serverURL = script
            } else {
                serverURL = resourceURL.appendingPathComponent("jucee-engine")
            }
        } else {
            return nil
        }

        let port = env[portOverrideEnv].flatMap(Int.init).flatMap {
            (1...65535).contains($0) ? $0 : nil
        } ?? storedPort ?? defaultPort

        return Plan(
            serverURL: serverURL,
            consoleDir: resourceURL?.appendingPathComponent("console"),
            downloaderURL: resourceURL?.appendingPathComponent("download_model.sh"),
            engineDir: resourceURL.flatMap { url -> URL? in
                let dir = url.appendingPathComponent("metal")
                let sources = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
                return sources.contains { $0.hasSuffix(".metal") } ? url : nil
            },
            appBundleURL: resourceURL.flatMap { url -> URL? in
                let zip = url.appendingPathComponent("app/Jucee.app.zip")
                return FileManager.default.fileExists(atPath: zip.path) ? zip : nil
            },
            installRoot: resourceURL?
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .deletingLastPathComponent(),
            modelsDir: homeDirectory.appendingPathComponent("Models"),
            port: port,
            isOverride: isOverride
        )
    }

    static func consoleURL(fromLine line: String) -> URL? {
        let bare = line.hasSuffix("\r") ? String(line.dropLast()) : line
        guard let prefix = consoleLinePrefixes.first(where: { bare.hasPrefix($0) }) else { return nil }
        let token = bare.dropFirst(prefix.count)
            .prefix { !$0.isWhitespace }
        guard var components = URLComponents(string: String(token)),
              components.scheme == "http",
              let host = components.host, !host.isEmpty,
              let port = components.port, (1...65535).contains(port)
        else { return nil }
        if host == "0.0.0.0" || host == "*" {
            components.host = "127.0.0.1"
        }
        return components.url
    }

    static func isNoConsoleLine(_ line: String) -> Bool {
        let bare = line.hasSuffix("\r") ? String(line.dropLast()) : line
        return noConsoleLines.contains(where: { bare.hasPrefix($0) })
    }

    static func serverMessage(fromLine line: String) -> String? {
        let bare = line.hasSuffix("\r") ? String(line.dropLast()) : line
        let matched = messagePrefixes.compactMap { prefix -> (Range<String.Index>, String)? in
            guard let r = bare.range(of: prefix, options: .backwards) else { return nil }
            return (r, prefix)
        }.max(by: { $0.0.lowerBound < $1.0.lowerBound })
        guard let (range, _) = matched else { return nil }
        let message = bare[range.upperBound...]
        guard !message.isEmpty, !message.hasPrefix("console ") else { return nil }
        return String(message)
    }

    static let supervisorScript = "supervisor/jucee-supervisor"

    static let legacySupervisorScript = "supervisor/ds4-supervisor"

    static func isDS4Server(commandLine: String) -> Bool {
        if commandLine.split(separator: " ").contains(where: {
            let name = URL(fileURLWithPath: String($0)).lastPathComponent
            return name == "jucee-engine" || name == "ds4-server"
        }) { return true }
        return commandLine.split(separator: " ").contains {
            $0.hasSuffix(supervisorScript) || $0.hasSuffix(legacySupervisorScript)
        }
    }

    static let buildCommitInfoKey = "JuceeBuildCommit"

    static func bundleBuildCommit(infoDictionary: [String: Any]?) -> String {
        if let commit = infoDictionary?[buildCommitInfoKey] as? String, !commit.isEmpty {
            return commit
        }
        return (infoDictionary?["CFBundleShortVersionString"] as? String) ?? ""
    }

    static func buildIsOurs(reported: String, appVersion: String) -> Bool {
        let appHalf = appVersion.split(separator: "-").last.map(String.init) ?? ""
        guard !appHalf.isEmpty else { return true }
        return reported.hasSuffix("-" + appHalf) || reported == appHalf
    }

}
