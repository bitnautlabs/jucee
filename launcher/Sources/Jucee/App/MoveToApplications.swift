import AppKit
import Foundation
import OSLog

enum MoveToApplications {
    static func promptIfNeeded(appleEventPropData: OSType?) -> Bool {
        let bundleURL = Bundle.main.bundleURL
        let decision = MoveToApplicationsPolicy.decide(
            bundleURL: bundleURL,
            home: ServerLauncher.homeDirectory,
            arguments: CommandLine.arguments,
            appleEventPropData: appleEventPropData
        )
        guard case .offer(let destinationDirectory) = decision else { return false }

        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)

        let alert = NSAlert()
        alert.alertStyle = .informational
        alert.messageText = "Move Jucee to Applications?"
        alert.informativeText = destinationDirectory.path == "/Applications"
            ? "Jucee can move itself to your Applications folder so updates and Thunderbolt setup work automatically."
            : "Jucee can move itself to your user Applications folder so updates and Thunderbolt setup work automatically."
        alert.addButton(withTitle: "Move to Applications")
        alert.addButton(withTitle: "Not Now")
        guard alert.runModal() == .alertFirstButtonReturn else { return false }

        let canRemoveSource = !MoveToApplicationsPolicy.isTranslocated(bundleURL)
            && FileManager.default.isWritableFile(atPath: bundleURL.deletingLastPathComponent().path)

        do {
            let installedURL = try MoveToApplicationsPolicy.installBundle(
                from: bundleURL,
                into: destinationDirectory,
                removeSource: canRemoveSource,
                copy: { src, dst in
                    try Self.dittoCopy(from: src, to: dst)
                },
                clearQuarantine: { url in
                    Self.stripQuarantine(at: url)
                }
            )
            os_log(.info, "moved Jucee to %{public}@; relaunching", installedURL.path)
            relaunch(installedURL)
            exit(0)
        } catch {
            os_log(.error, "could not move Jucee to Applications: %{public}@", error.localizedDescription)
            let errAlert = NSAlert()
            errAlert.alertStyle = .warning
            errAlert.messageText = "Could not move Jucee to Applications"
            errAlert.informativeText = "\(error.localizedDescription)\n\nDrag Jucee.app into Applications in Finder, then open it from there."
            errAlert.addButton(withTitle: "OK")
            errAlert.runModal()
            return false
        }
    }

    private static func dittoCopy(from source: URL, to destination: URL) throws {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        task.arguments = [source.path, destination.path]
        let pipe = Pipe()
        task.standardError = pipe
        try task.run()
        task.waitUntilExit()
        if task.terminationStatus != 0 {
            let msg = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines) ?? "ditto failed"
            throw NSError(domain: "com.jucee.launcher", code: Int(task.terminationStatus),
                          userInfo: [NSLocalizedDescriptionKey: msg.isEmpty ? "ditto failed" : msg])
        }
    }

    private static func stripQuarantine(at url: URL) {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/xattr")
        task.arguments = ["-d", "-r", "com.apple.quarantine", url.path]
        task.standardOutput = FileHandle.nullDevice
        task.standardError = FileHandle.nullDevice
        try? task.run()
        task.waitUntilExit()
    }

    private static func relaunch(_ bundleURL: URL) {
        let quoted = MoveToApplicationsPolicy.shellSingleQuoted(bundleURL.path)
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/sh")
        task.arguments = ["-c", "sleep 1; /usr/bin/open -n -a \(quoted)"]
        try? task.run()
    }
}
