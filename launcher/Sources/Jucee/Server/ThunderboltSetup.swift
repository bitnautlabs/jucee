import AppKit
import Foundation
import OSLog

final class ThunderboltSetup {
    static let shared = ThunderboltSetup()

    private(set) var needed = false
    private(set) var checked = false
    private(set) var applying = false
    private(set) var reason = ""
    private(set) var lastError = ""

    private var offeredThisRun = false
    private var timer: Timer?
    private let queue = DispatchQueue(label: "com.jucee.thunderbolt-setup")
    var onChange: (() -> Void)?

    private static let installDir = "/Library/Application Support/Jucee"

    static func escapeAppleScriptString(_ text: String) -> String {
        text.replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
    }

    static func installAppleScript(scriptPath: String, installDir: String) -> String {
        let escapedScript = escapeAppleScriptString(scriptPath)
        let escapedDir = escapeAppleScriptString(installDir)
        return """
            do shell script "/bin/bash " & quoted form of "\(escapedScript)" & \
            " --install " & quoted form of "\(escapedDir)" \
            with prompt "Jucee wants to set up the Thunderbolt ports." \
            with administrator privileges
            """
    }

    private var script: URL? {
        guard let url = Bundle.main.resourceURL?
            .appendingPathComponent("installer/jucee-thunderbolt-setup.sh"),
              FileManager.default.fileExists(atPath: url.path) else { return nil }
        return url
    }

    var available: Bool { script != nil }

    func leaveOfferToSetup() {
        offeredThisRun = true
    }

    func start() {
        guard script != nil else { return }
        recheck()
        timer = Watch.every(30) { [weak self] _ in
            self?.recheck()
        }
    }

    private func run(_ flag: String) -> (Int32, String) {
        guard let script else { return (2, "") }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/bash")
        p.arguments = [script.path, flag]
        let out = Pipe()
        p.standardOutput = out
        p.standardError = out
        do { try p.run() } catch { return (2, "\(error)") }
        let data = out.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return (p.terminationStatus,
                String(data: data, encoding: .utf8)?
                    .trimmingCharacters(in: .whitespacesAndNewlines) ?? "")
    }

    private func recheck() {
        queue.async { [weak self] in
            guard let self else { return }
            let (checkedCode, why) = self.run("--check")
            let needed = checkedCode == 1
            DispatchQueue.main.async {
                let firstCheck = !self.checked
                let changed = needed != self.needed || firstCheck
                self.checked = true
                self.needed = needed
                self.reason = needed ? why : ""
                if !needed { self.lastError = "" }
                if changed {
                    if needed { os_log(.info, "thunderbolt: not set up: %{public}@", why) }
                    self.onChange?()
                }
                if needed && !self.offeredThisRun && !self.applying {
                    self.offeredThisRun = true
                    self.offer()
                }
            }
        }
    }

    func offer() {
        ThunderboltSetupPrompt.show(icon: NSApp.applicationIconImage) { [weak self] setUp in
            guard setUp else {
                os_log(.info, "thunderbolt: setup declined for now")
                return
            }
            self?.apply(fromPage: false)
        }
    }

    func setUpFromPage() {
        apply(fromPage: true)
    }

    private func apply(fromPage: Bool) {
        guard let script, !applying else {
            onChange?()
            return
        }
        applying = true
        lastError = ""
        onChange?()
        let source = Self.installAppleScript(scriptPath: script.path, installDir: Self.installDir)
        queue.async { [weak self] in
            guard let self else { return }
            guard let appleScript = NSAppleScript(source: source) else {
                DispatchQueue.main.async {
                    self.applying = false
                    self.lastError = "Could not start the Thunderbolt setup prompt."
                    self.onChange?()
                }
                return
            }
            var error: NSDictionary?
            _ = appleScript.executeAndReturnError(&error)
            let cancelled = error?[NSAppleScript.errorNumber] as? Int == -128
            let scriptErr = error?[NSAppleScript.errorMessage] as? String ?? (error.map { "\($0)" } ?? "")
            if error != nil, !cancelled {
                os_log(.error, "thunderbolt: the setup script said: %{public}@", scriptErr)
            }
            if cancelled {
                DispatchQueue.main.async {
                    self.applying = false
                    self.lastError = ""
                    os_log(.info, "thunderbolt: password prompt cancelled")
                    self.onChange?()
                }
                return
            }
            self.queue.asyncAfter(deadline: .now() + 3) {
                let (checkedCode, why) = self.run("--check")
                DispatchQueue.main.async {
                    self.applying = false
                    self.checked = true
                    self.needed = checkedCode == 1
                    self.reason = self.needed ? why : ""
                    if checkedCode == 0 {
                        self.lastError = ""
                        os_log(.info, "thunderbolt: set up")
                    } else {
                        self.lastError = why.isEmpty ? (scriptErr.isEmpty ? "Thunderbolt is not set up yet." : scriptErr) : why
                        os_log(.error, "thunderbolt: still not set up: %{public}@", self.lastError)
                        if !fromPage {
                            let failed = NSAlert()
                            failed.messageText = "Thunderbolt is not set up yet"
                            failed.informativeText = """
                                \(self.lastError.replacingOccurrences(of: "; ", with: "\n"))

                                Close System Settings if it is open, then choose Set Up \
                                Thunderbolt… from the Jucee menu.
                                """
                            ThunderboltSetupPrompt.tell(failed)
                        }
                    }
                    self.onChange?()
                }
            }
        }
    }
}
