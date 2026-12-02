import Foundation

enum UpdateInstaller {
    static let label = "com.ds4.launcher.update"

    static func scriptPath(home: URL) -> URL {
        home.appendingPathComponent(".jucee/install-update.sh")
    }

    static func plistPath(home: URL) -> URL {
        home.appendingPathComponent("Library/LaunchAgents/\(label).plist")
    }

    static func agentLogPath(home: URL) -> URL {
        home.appendingPathComponent(".jucee/update.agent.log")
    }

    static func logPath(home: URL) -> URL {
        home.appendingPathComponent(".jucee/update.log")
    }

    static func lastLogLine(home: URL) -> String? {
        guard let text = try? String(contentsOf: logPath(home: home), encoding: .utf8) else {
            return nil
        }
        return text.split(separator: "\n").last.map(String.init)
    }

    static func mayInstall(armed: Bool, installHeld: Bool?) -> Bool {
        armed && installHeld == false
    }

    static func installHeld(fromInstance object: [String: Any]?) -> Bool? {
        guard let object, let holder = object["installHeldBy"] else { return nil }
        return !(holder is NSNull)
    }

    enum ArmError: Error, CustomStringConvertible {
        case noInstallerInBundle
        case cannotCopy(String)
        case cannotWrite(String)

        var description: String {
            switch self {
            case .noInstallerInBundle:
                return "this bundle has no update installer in it"
            case .cannotCopy(let what): return "could not write \(what)"
            case .cannotWrite(let what): return "could not write \(what)"
            }
        }
    }

    static func bundledInstaller() -> URL? {
        let fm = FileManager.default
        var candidates: [URL] = []
        if let resources = Bundle.main.resourceURL {
            candidates.append(resources.appendingPathComponent("installer/jucee-install-update.sh"))
        }
        candidates.append(Bundle.main.bundleURL
            .appendingPathComponent("Contents/Resources/installer/jucee-install-update.sh"))
        if let exe = Bundle.main.executableURL {
            candidates.append(exe.deletingLastPathComponent()
                .appendingPathComponent("Jucee_Jucee.bundle/Contents/Resources/installer/jucee-install-update.sh"))
        }
        return candidates.first { fm.fileExists(atPath: $0.path) }
    }

    struct ArmedUpdate {
        let plist: URL
        let script: URL
        let manifest: URL
        let installRoot: URL
        let port: Int
        let pid: Int32
    }

    @discardableResult
    static func arm(manifest: URL, installRoot: URL, installer: URL, port: Int, pid: Int32,
                    home: URL = FileManager.default.homeDirectoryForCurrentUser) throws -> ArmedUpdate {
        let source = installer
        let fm = FileManager.default
        let script = scriptPath(home: home)
        let agents = plistPath(home: home).deletingLastPathComponent()
        do {
            try fm.createDirectory(at: script.deletingLastPathComponent(),
                                   withIntermediateDirectories: true)
            try fm.createDirectory(at: agents, withIntermediateDirectories: true)
        } catch {
            throw ArmError.cannotWrite(script.deletingLastPathComponent().path)
        }
        do {
            if fm.fileExists(atPath: script.path) { try fm.removeItem(at: script) }
            try fm.copyItem(at: source, to: script)
            try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
        } catch {
            throw ArmError.cannotCopy(script.path)
        }

        let plist = plistPath(home: home)
        try? fm.removeItem(at: plist)
        return ArmedUpdate(plist: plist, script: script, manifest: manifest,
                           installRoot: installRoot, port: port, pid: pid)
    }

    static func writeAgent(_ armed: ArmedUpdate,
                           home: URL = FileManager.default.homeDirectoryForCurrentUser) throws {
        let arguments = ["/bin/sh", armed.script.path,
                         "--manifest", armed.manifest.path,
                         "--install-root", armed.installRoot.path,
                         "--pid", String(armed.pid),
                         "--port", String(armed.port),
                         "--plist", armed.plist.path,
                         "--label", label]
        let body: [String: Any] = [
            "Label": label,
            "ProgramArguments": arguments,
            "RunAtLoad": true,
            "StandardOutPath": agentLogPath(home: home).path,
            "StandardErrorPath": agentLogPath(home: home).path,
        ]
        do {
            let data = try PropertyListSerialization.data(fromPropertyList: body,
                                                          format: .xml, options: 0)
            try data.write(to: armed.plist)
        } catch {
            throw ArmError.cannotWrite(armed.plist.path)
        }
    }

    @discardableResult
    static func load(plist: URL) -> Bool {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        task.arguments = ["bootstrap", "gui/\(getuid())", plist.path]
        do {
            try task.run()
        } catch {
            return false
        }
        task.waitUntilExit()
        return task.terminationStatus == 0
    }
}
