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
struct UpdateInstallerCheck {
    static func main() throws {
        let home = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("ds4-update-installer-\(getpid())")
        let fm = FileManager.default
        defer { try? fm.removeItem(at: home) }
        try fm.createDirectory(at: home, withIntermediateDirectories: true)

        try require(!UpdateInstaller.mayInstall(armed: true, installHeld: true),
                    "the supervisor names something holding this machine: installing would cut it")
        try require(!UpdateInstaller.mayInstall(armed: true, installHeld: nil),
                    "the supervisor did not answer: unknown is not idle")
        try require(!UpdateInstaller.mayInstall(armed: false, installHeld: false),
                    "nothing is armed: there is nothing to install")
        try require(UpdateInstaller.mayInstall(armed: true, installHeld: false),
                    "a staged build and nothing holding the machine: this is the case to install")
        try require(UpdateInstaller.installHeld(fromInstance: ["installHeldBy": NSNull()]) == false,
                    "installHeldBy null reads as nothing holding the machine")
        try require(UpdateInstaller.installHeld(fromInstance: ["installHeldBy": "a model is loaded"]) == true,
                    "installHeldBy with a reason reads as held")
        try require(UpdateInstaller.installHeld(fromInstance: ["state": "off"]) == nil,
                    "a supervisor that sends no installHeldBy is not read as idle")

        let manifest = home.appendingPathComponent(".jucee/updates/Jucee.app.json")
        try fm.createDirectory(at: manifest.deletingLastPathComponent(),
                               withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: manifest)
        let root = home.appendingPathComponent("Applications")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)

        let script = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/Jucee/Resources/installer/jucee-install-update.sh")
        let armed = try UpdateInstaller.arm(manifest: manifest, installRoot: root,
                                            installer: script, port: 8000, pid: 4242,
                                            home: home)
        try require(!fm.fileExists(atPath: armed.plist.path),
                    "arming alone must not leave an agent that runs at login")
        try UpdateInstaller.writeAgent(armed, home: home)
        let data = try Data(contentsOf: armed.plist)
        let object = try PropertyListSerialization.propertyList(from: data, format: nil)
        let dict = object as? [String: Any] ?? [:]
        try require(dict["RunAtLoad"] as? Bool == true,
                    "and runs when it is loaded — which the app does as it quits")
        let args = dict["ProgramArguments"] as? [String] ?? []
        try require(args.contains(UpdateInstaller.scriptPath(home: home).path),
                    "which is the copy outside the bundle")

        print("✓ update installer: the app hands over when nothing is running, and the agent runs the copy")
    }
}
