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

        print(failed == 0 ? "first-run: ok" : "first-run: \(failed) failed")
        exit(failed == 0 ? 0 : 1)
    }
}
