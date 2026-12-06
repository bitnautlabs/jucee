import Foundation

@main
struct FirstRunCheck {
    static func main() {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("jucee-first-run-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        var failed = 0
        func require(_ ok: Bool, _ what: String) {
            print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
            if !ok { failed += 1 }
        }

        let freshHome = root.appendingPathComponent("fresh")
        try? fm.createDirectory(at: freshHome, withIntermediateDirectories: true)
        require(FirstRunPolicy.shouldOpenWizard(home: freshHome),
                "a clean home opens the setup wizard")
        require(!FirstRunPolicy.shouldOpenWizardOnLaunch(
            home: freshHome,
            arguments: ["/Applications/Jucee.app/Contents/MacOS/Jucee", "--background"],
            appleEventPropData: nil
        ), "a --background launch on a fresh Mac does not pop the wizard on a headless screen")
        require(!FirstRunPolicy.shouldOpenWizardOnLaunch(
            home: freshHome,
            arguments: ["/Applications/Jucee.app/Contents/MacOS/Jucee"],
            appleEventPropData: FirstRunPolicy.loginItemProp
        ), "a login-item launch on a fresh Mac does not pop the wizard")
        require(FirstRunPolicy.shouldOpenWizard(home: freshHome),
                "skipping the wizard on a --background launch leaves first-run unmarked for the next manual launch")

        let partialHome = root.appendingPathComponent("partial")
        let partialState = partialHome.appendingPathComponent(".jucee")
        try? fm.createDirectory(at: partialState.appendingPathComponent("updates"), withIntermediateDirectories: true)
        fm.createFile(atPath: partialState.appendingPathComponent("node.json").path, contents: Data())
        fm.createFile(atPath: partialState.appendingPathComponent("port").path, contents: Data("47291".utf8))
        fm.createFile(atPath: partialState.appendingPathComponent("download.lock").path, contents: Data())
        require(FirstRunPolicy.shouldOpenWizard(home: partialHome),
                "a ~/.jucee folder with node.json and port but no models.ini or .setup-shown still opens the wizard")

        fm.createFile(atPath: FirstRunPolicy.markerURL(home: partialHome).path, contents: Data())
        require(!FirstRunPolicy.shouldOpenWizard(home: partialHome),
                "writing ~/.jucee/.setup-shown marks first-run complete")

        try? fm.removeItem(at: partialState)
        require(FirstRunPolicy.shouldOpenWizard(home: partialHome),
                "deleting ~/.jucee resets first-run cleanly")

        let legacyHome = root.appendingPathComponent("legacy")
        let legacyDir = legacyHome.appendingPathComponent(".ds4")
        try? fm.createDirectory(at: legacyDir, withIntermediateDirectories: true)
        fm.createFile(atPath: legacyDir.appendingPathComponent("models.ini").path, contents: Data())
        require(!FirstRunPolicy.shouldOpenWizard(home: legacyHome),
                "an existing ~/.ds4/models.ini skips the wizard")
        require(!fm.fileExists(atPath: legacyHome.appendingPathComponent(".jucee").path),
                "checking ~/.ds4/models.ini does not create ~/.jucee prematurely")

        let configuredHome = root.appendingPathComponent("configured")
        let configuredDir = configuredHome.appendingPathComponent(".jucee")
        try? fm.createDirectory(at: configuredDir, withIntermediateDirectories: true)
        fm.createFile(atPath: configuredDir.appendingPathComponent("models.ini").path, contents: Data())
        require(!FirstRunPolicy.shouldOpenWizard(home: configuredHome),
                "an existing ~/.jucee/models.ini skips the wizard")

        require(FirstRunPolicy.shouldOpenConsoleOnLaunch(
            arguments: ["/Applications/Jucee.app/Contents/MacOS/Jucee"],
            isDefaultLaunch: true,
            appleEventPropData: nil,
            wizardPending: false
        ), "an explicit default launch after setup opens the Console window")

        require(!FirstRunPolicy.shouldOpenConsoleOnLaunch(
            arguments: ["/Applications/Jucee.app/Contents/MacOS/Jucee"],
            isDefaultLaunch: true,
            appleEventPropData: nil,
            wizardPending: true
        ), "when the wizard is pending, console auto-open yields to the wizard")

        require(!FirstRunPolicy.shouldOpenConsoleOnLaunch(
            arguments: ["/Applications/Jucee.app/Contents/MacOS/Jucee", "--background"],
            isDefaultLaunch: true,
            appleEventPropData: nil,
            wizardPending: false
        ), "a --background launch stays silent in the menu bar")

        require(!FirstRunPolicy.shouldOpenConsoleOnLaunch(
            arguments: ["/Applications/Jucee.app/Contents/MacOS/Jucee"],
            isDefaultLaunch: true,
            appleEventPropData: FirstRunPolicy.loginItemProp,
            wizardPending: false
        ), "a login-item launch stays silent in the menu bar")

        require(!FirstRunPolicy.shouldOpenConsoleOnLaunch(
            arguments: ["/Applications/Jucee.app/Contents/MacOS/Jucee"],
            isDefaultLaunch: true,
            appleEventPropData: FirstRunPolicy.serviceItemProp,
            wizardPending: false
        ), "a service-item launch stays silent in the menu bar")

        require(!FirstRunPolicy.shouldOpenConsoleOnLaunch(
            arguments: ["/Applications/Jucee.app/Contents/MacOS/Jucee"],
            isDefaultLaunch: false,
            appleEventPropData: nil,
            wizardPending: false
        ), "a non-default launch does not force the Console window open")

        require(!FirstRunPolicy.shouldAlertStartupFailure(
            waitingForInitialWindow: true,
            serverCrashed: true,
            crashCount: 1,
            hasHardFailure: false,
            alreadyPresented: false
        ), "a single transient crash lets the automatic retry recover without flashing an alert")

        require(FirstRunPolicy.shouldAlertStartupFailure(
            waitingForInitialWindow: true,
            serverCrashed: true,
            crashCount: 1,
            hasHardFailure: true,
            alreadyPresented: false
        ), "a hard non-recoverable launch failure alerts immediately")

        require(FirstRunPolicy.shouldAlertStartupFailure(
            waitingForInitialWindow: true,
            serverCrashed: true,
            crashCount: 2,
            hasHardFailure: false,
            alreadyPresented: false
        ), "a repeated startup crash alerts when the retry also fails")

        require(!FirstRunPolicy.shouldAlertStartupFailure(
            waitingForInitialWindow: false,
            serverCrashed: true,
            crashCount: 2,
            hasHardFailure: true,
            alreadyPresented: false
        ), "a background or already-opened launch does not pop a startup crash alert")

        require(!FirstRunPolicy.shouldAlertStartupFailure(
            waitingForInitialWindow: true,
            serverCrashed: false,
            crashCount: 2,
            hasHardFailure: true,
            alreadyPresented: false
        ), "a starting or running server does not trigger a startup crash alert")

        require(!FirstRunPolicy.shouldAlertStartupFailure(
            waitingForInitialWindow: true,
            serverCrashed: true,
            crashCount: 2,
            hasHardFailure: true,
            alreadyPresented: true
        ), "a startup crash alert does not stack while one is already presented")

        let detailed = FirstRunPolicy.startupFailureMessage(detail: "port 47291 is taken")
        require(detailed.contains("port 47291 is taken") && detailed.contains("log"),
                "startup failure message includes the server failure detail and points to the log")

        let fallback = FirstRunPolicy.startupFailureMessage(detail: "   ")
        require(!fallback.hasPrefix("\n") && fallback.contains("log"),
                "blank failure detail falls back to a clear startup error message")

        let withCLT = FirstRunPolicy.bundledOmpFlags(
            developerDir: "/Library/Developer/CommandLineTools",
            pathEntries: ["/usr/bin", "/bin"],
            isExecutable: { $0 == "/Library/Developer/CommandLineTools/usr/bin/python3"
                || $0 == "/Library/Developer/CommandLineTools/usr/bin/git" }
        )
        require(!withCLT.disablePython && !withCLT.disableLSP,
                "a Mac with Xcode Command Line Tools keeps bundled omp Python and LSP enabled")

        let stockMac = FirstRunPolicy.bundledOmpFlags(
            developerDir: nil,
            pathEntries: ["/usr/bin", "/bin", "/usr/sbin", "/sbin"],
            isExecutable: { $0 == "/usr/bin/python3" }
        )
        require(stockMac.disablePython && stockMac.disableLSP,
                "a stock Mac without Command Line Tools disables bundled omp Python and LSP to avoid CLT prompts")

        let emptyDevDir = FirstRunPolicy.bundledOmpFlags(
            developerDir: "/var/empty\n",
            pathEntries: ["/usr/bin", "/bin"],
            isExecutable: { $0 == "/usr/bin/python3" }
        )
        require(emptyDevDir.disablePython && emptyDevDir.disableLSP,
                "a DEVELOPER_DIR without tools disables bundled omp Python and LSP")

        let brewPythonFirst = FirstRunPolicy.bundledOmpFlags(
            developerDir: nil,
            pathEntries: ["/opt/homebrew/bin", "/usr/bin", "/bin"],
            isExecutable: { $0 == "/opt/homebrew/bin/python3" || $0 == "/usr/bin/python3" }
        )
        require(!brewPythonFirst.disablePython && brewPythonFirst.disableLSP,
                "a non-shim python3 before /usr/bin keeps Python enabled while still disabling LSP without CLT")

        let usrBinBeforeBrew = FirstRunPolicy.bundledOmpFlags(
            developerDir: nil,
            pathEntries: ["/usr/bin/", "/opt/homebrew/bin"],
            isExecutable: { $0 == "/opt/homebrew/bin/python3" || $0 == "/usr/bin/python3" }
        )
        require(usrBinBeforeBrew.disablePython && usrBinBeforeBrew.disableLSP,
                "trailing-slash /usr/bin before Homebrew still disables Python because the shim resolves first")

        let stub = "/usr/bin/python3"
        let resolveStubSpellings: (String) -> String = { path in
            path == "/usr/bin/../bin/python3" || path == "/opt/shims/python3" ? stub : path
        }
        let dotDotUsrBin = FirstRunPolicy.bundledOmpFlags(
            developerDir: nil,
            pathEntries: ["/usr/bin/../bin", "/opt/homebrew/bin"],
            isExecutable: { $0 == "/usr/bin/../bin/python3" || $0 == "/opt/homebrew/bin/python3" },
            resolve: resolveStubSpellings
        )
        require(dotDotUsrBin.disablePython,
                "/usr/bin/../bin first on PATH runs the shim, so Python is disabled")

        let linkedStub = FirstRunPolicy.bundledOmpFlags(
            developerDir: nil,
            pathEntries: ["/opt/shims", "/opt/homebrew/bin"],
            isExecutable: { $0 == "/opt/shims/python3" || $0 == "/opt/homebrew/bin/python3" },
            resolve: resolveStubSpellings
        )
        require(linkedStub.disablePython,
                "a python3 symlink to the shim first on PATH is the shim, so Python is disabled")

        let linkedBrew = FirstRunPolicy.bundledOmpFlags(
            developerDir: nil,
            pathEntries: ["/opt/tools/bin", "/usr/bin"],
            isExecutable: { $0 == "/opt/tools/bin/python3" || $0 == stub },
            resolve: { $0 == "/opt/tools/bin/python3" ? "/opt/homebrew/Cellar/python@3.13/bin/python3.13" : $0 }
        )
        require(!linkedBrew.disablePython,
                "a python3 symlink to a real Python first on PATH keeps Python enabled")

        print(failed == 0 ? "first-run: ok" : "first-run: \(failed) failed")
        exit(failed == 0 ? 0 : 1)
    }
}
