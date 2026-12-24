import AppKit

func buttons(in view: NSView?) -> [NSButton] {
    guard let view else { return [] }
    return view.subviews.flatMap { ($0 as? NSButton).map { [$0] } ?? buttons(in: $0) }
}

func click(_ title: String, in window: NSWindow?) -> Bool {
    guard let b = buttons(in: window?.contentView).first(where: { $0.title == title }) else {
        return false
    }
    b.performClick(nil)
    return true
}

@main
struct SetupPromptCheck {
    static func main() {
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.accessory)
        var failed = 0
        func require(_ ok: Bool, _ what: String) {
            print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
            if !ok { failed += 1 }
        }

        var answers: [Bool] = []
        let started = Date()
        ThunderboltSetupPrompt.show(icon: nil) { answers.append($0) }
        require(Date().timeIntervalSince(started) < 1.0 && answers.isEmpty,
                "showing the window comes straight back, with nobody having answered")
        let first = ThunderboltSetupPrompt.showing
        require(first?.isVisible == true, "and the window is on screen")
        require(first?.hidesOnDeactivate == false,
                "the panel stays visible when the user clicks another window")
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
        require(first?.isVisible == true, "the panel remains visible after the run loop spins")

        let trickyPath = "/Users/O\"Brien\\Apps/Jucee.app/Contents/Resources/installer/jucee-thunderbolt-setup.sh"
        let scriptSrc = ThunderboltSetup.installAppleScript(
            scriptPath: trickyPath,
            installDir: "/Library/Application Support/Jucee"
        )
        require(scriptSrc.contains("\\\"Brien\\\\Apps"),
                "AppleScript escapes quotes and backslashes in bundle paths")
        var compileErr: NSDictionary?
        let compiled = NSAppleScript(source: scriptSrc)?.compileAndReturnError(&compileErr) == true
        require(compiled && compileErr == nil,
                "escaped AppleScript compiles cleanly")

        let fwSrc = ThunderboltSetup.firewallAppleScript(scriptPath: trickyPath)
        require(fwSrc.contains("--firewall") && fwSrc.contains("\\\"Brien\\\\Apps"),
                "firewall AppleScript targets --firewall and escapes bundle paths")
        var fwErr: NSDictionary?
        let fwCompiled = NSAppleScript(source: fwSrc)?.compileAndReturnError(&fwErr) == true
        require(fwCompiled && fwErr == nil,
                "escaped firewall AppleScript compiles cleanly")

        let formatted = ThunderboltSetup.formatFailureMessage(
            why: "Thunderbolt 2 (en15) has no network service of its own; Thunderbolt 3 (en3) has no network service of its own",
            scriptErr: "Unable to access the System Configuration database."
        )
        require(formatted.contains("Unable to access the System Configuration database.")
                && formatted.contains("Thunderbolt 2 (en15)"),
                "formatFailureMessage preserves scriptErr alongside missing-port details")

        ThunderboltSetupPrompt.show(icon: nil) { answers.append($0) }
        require(ThunderboltSetupPrompt.showing === first,
                "asked again while it is up, the same window is brought forward")

        require(click("Set Up", in: first), "the window has a Set Up button")
        require(answers == [true], "Set Up answers true, once")
        require(ThunderboltSetupPrompt.showing == nil && first?.isVisible == false,
                "and the window is gone")

        ThunderboltSetupPrompt.show(icon: nil) { answers.append($0) }
        require(click("Not Now", in: ThunderboltSetupPrompt.showing), "the window has a Not Now button")
        require(answers == [true, false], "Not Now answers false")

        let alert = NSAlert()
        alert.messageText = "Thunderbolt is not set up yet"
        let told = Date()
        ThunderboltSetupPrompt.tell(alert)
        require(Date().timeIntervalSince(told) < 1.0 && alert.window.isVisible,
                "the not-set-up alert comes straight back, on screen")
        require(click("OK", in: alert.window) && !alert.window.isVisible,
                "and its own button closes it")

        print(failed == 0 ? "setup prompt: ok" : "setup prompt: \(failed) failed")
        exit(failed == 0 ? 0 : 1)
    }
}
