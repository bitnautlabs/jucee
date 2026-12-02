import Foundation

private enum CheckError: Error, CustomStringConvertible {
    case failed(String)
    var description: String {
        switch self {
        case .failed(let message): return message
        }
    }
}

private func require(_ condition: @autoclosure () -> Bool, _ message: String) throws {
    if !condition() { throw CheckError.failed(message) }
}

@main
struct BundlePathsCheck {
    static func main() throws {
        let root = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("ds4-bundle-paths-\(getpid())")
        let fm = FileManager.default
        defer { try? fm.removeItem(at: root) }

        let script = root.appendingPathComponent(
            "Contents/Resources/\(LaunchContract.supervisorScript)")
        try fm.createDirectory(at: script.deletingLastPathComponent(),
                               withIntermediateDirectories: true)
        try Data("#!/bin/sh\n".utf8).write(to: script)

        try require(ServerLauncher.supervisorPath(in: root) == script.path,
                    "the bundled supervisor is found where the bundle puts it")

        let exeDir = root.appendingPathComponent("Contents/MacOS")
        try fm.createDirectory(at: exeDir, withIntermediateDirectories: true)
        try require(!ServerLauncher.bundleIsLaunchable(root),
                    "a bundle with no executable is not one to restart into")
        let name = Bundle.main.executableURL?.lastPathComponent ?? "Jucee"
        let fake = exeDir.appendingPathComponent(name)
        try Data("#!/bin/sh\n".utf8).write(to: fake)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: fake.path)
        try require(ServerLauncher.bundleIsLaunchable(root),
                    "and one with an executable in it is what the relaunch waits for")

        let own: Set<String> = ["192.168.139.3", "192.168.16.22", "mbp.local"]
        let fromIP = URL(string: "http://192.168.139.3:47291/?tab=chat&login=secret&theme=dark")!
        try require(
            ConsoleOpenPolicy.loopbackRewrite(for: fromIP, ownPort: 47291, ownHosts: own)?.absoluteString
                == "http://127.0.0.1:47291/?tab=chat&theme=dark",
            "navigating to this Mac's LAN IP rewrites to 127.0.0.1 and drops login")
        let fromHost = URL(string: "http://MBP.local:47291/?login=secret")!
        try require(
            ConsoleOpenPolicy.loopbackRewrite(for: fromHost, ownPort: 47291, ownHosts: own)?.absoluteString
                == "http://127.0.0.1:47291/",
            "navigating to this Mac's mDNS name rewrites cleanly without a dangling query")
        let peer = URL(string: "http://192.168.16.88:47291/?tab=chat&login=secret")!
        try require(
            ConsoleOpenPolicy.loopbackRewrite(for: peer, ownPort: 47291, ownHosts: own) == nil,
            "a peer Mac's address is never rewritten to loopback")
        let alreadyLocal = URL(string: "http://127.0.0.1:47291/?tab=chat")!
        try require(
            ConsoleOpenPolicy.loopbackRewrite(for: alreadyLocal, ownPort: 47291, ownHosts: own) == nil,
            "loopback URLs are not rewritten again")
        let otherPort = URL(string: "http://192.168.16.22:8080/")!
        try require(
            ConsoleOpenPolicy.loopbackRewrite(for: otherPort, ownPort: 47291, ownHosts: own) == nil,
            "other ports on this Mac are not rewritten")

        print("✓ bundle paths: the supervisor is found where the bundle puts it")
    }
}
