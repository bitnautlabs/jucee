import Foundation

@main
struct QuitPolicyCheck {
    static func main() {
        var failed = 0
        func require(_ ok: Bool, _ what: String) {
            print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
            if !ok { failed += 1 }
        }

        let cmdQIdle = QuitPolicy.decide(
            source: .mainMenu,
            consoleOpen: true,
            serverRunning: true,
            loadedModel: nil,
            systemPoweringOff: false
        )
        if case .askKeepRunningOrQuit(let prompt) = cmdQIdle {
            require(prompt.title == "Keep Jucee running in the background?",
                    "Cmd+Q with console open and idle server asks whether to keep running in the background")
            require(prompt.message.contains("menu bar") && !prompt.message.contains("unloads"),
                    "idle Cmd+Q prompt mentions menu bar without claiming a model is loaded")
        } else {
            require(false, "Cmd+Q with console open and idle server must ask keep-running vs quit")
        }

        let cmdQModel = QuitPolicy.decide(
            source: .mainMenu,
            consoleOpen: true,
            serverRunning: true,
            loadedModel: "ds41f-mxfp4",
            systemPoweringOff: false
        )
        if case .askKeepRunningOrQuit(let prompt) = cmdQModel {
            require(prompt.message.contains("ds41f-mxfp4") && prompt.message.contains("unloads"),
                    "Cmd+Q with a loaded model names the model in the warning")
        } else {
            require(false, "Cmd+Q with console open and loaded model must ask keep-running vs quit")
        }

        let dockOpen = QuitPolicy.decide(
            source: .dock,
            consoleOpen: true,
            serverRunning: true,
            loadedModel: nil,
            systemPoweringOff: false
        )
        if case .askKeepRunningOrQuit = dockOpen {
            require(true, "Dock Quit with console open offers Keep Running in Background")
        } else {
            require(false, "Dock Quit with console open must offer Keep Running in Background")
        }

        require(QuitPolicy.decide(
            source: .dock,
            consoleOpen: false,
            serverRunning: true,
            loadedModel: nil,
            systemPoweringOff: false
        ) == .terminateImmediately,
                "Dock Quit with console already closed and no model loaded quits immediately")

        let dockClosedWithModel = QuitPolicy.decide(
            source: .dock,
            consoleOpen: false,
            serverRunning: true,
            loadedModel: "hy4-flash-q8",
            systemPoweringOff: false
        )
        if case .confirmQuitWithModel(let prompt) = dockClosedWithModel {
            require(prompt.message.contains("hy4-flash-q8"),
                    "Dock Quit with console closed and a model loaded confirms stopping that model")
        } else {
            require(false, "Dock Quit with console closed and a model loaded must confirm stopping the model")
        }

        require(QuitPolicy.decide(
            source: .statusMenu,
            consoleOpen: true,
            serverRunning: true,
            loadedModel: nil,
            systemPoweringOff: false
        ) == .terminateImmediately,
                "Menu Bar Quit Jucee while idle quits immediately even if console window is open")

        let statusWithModel = QuitPolicy.decide(
            source: .statusMenu,
            consoleOpen: true,
            serverRunning: true,
            loadedModel: "glm53-q4",
            systemPoweringOff: false
        )
        if case .confirmQuitWithModel(let prompt) = statusWithModel {
            require(prompt.message.contains("glm53-q4"),
                    "Menu Bar Quit Jucee while a model is loaded confirms before unloading it")
        } else {
            require(false, "Menu Bar Quit Jucee with a loaded model must confirm")
        }

        require(QuitPolicy.decide(
            source: .programmatic,
            consoleOpen: true,
            serverRunning: true,
            loadedModel: "ds41f-mxfp4",
            systemPoweringOff: false
        ) == .terminateImmediately,
                "programmatic quits (updates, trashed bundle, install-dmg osascript) never prompt")

        require(QuitPolicy.decide(
            source: .mainMenu,
            consoleOpen: true,
            serverRunning: true,
            loadedModel: "ds41f-mxfp4",
            systemPoweringOff: true
        ) == .terminateImmediately,
                "system shutdown/logout never prompts even with console open and a model loaded")

        require(QuitPolicy.decide(
            source: .mainMenu,
            consoleOpen: true,
            serverRunning: false,
            loadedModel: nil,
            systemPoweringOff: false
        ) == .terminateImmediately,
                "Cmd+Q when server is already stopped quits immediately")

        require(QuitPolicy.source(quitReason: nil, senderBundleID: "com.apple.dock") == .dock,
                "Dock / Cmd+Tab quit Apple Event maps to .dock")
        require(QuitPolicy.source(quitReason: nil, senderBundleID: nil) == .programmatic,
                "osascript quit Apple Event (no bundle ID) maps to .programmatic so install-dmg never hangs")
        require(QuitPolicy.source(quitReason: nil, senderBundleID: "com.apple.Terminal") == .programmatic,
                "non-Dock AppleScript sender maps to .programmatic")
        for reason in [QuitPolicy.logoutReason, QuitPolicy.reallyLogoutReason,
                       QuitPolicy.restartReason, QuitPolicy.showRestartReason,
                       QuitPolicy.shutdownReason, QuitPolicy.showShutdownReason,
                       QuitPolicy.quitAllReason] {
            require(QuitPolicy.source(quitReason: reason, senderBundleID: "com.apple.dock") == .programmatic,
                    "system quit reason \(reason) always maps to .programmatic")
        }

        require(QuitPolicy.activeModel(fromInstanceData: Data(#"{"state":"off","modelId":null}"#.utf8)) == nil,
                "off instance reports no active model")
        require(QuitPolicy.activeModel(fromInstanceData: Data(#"{"state":"failed","modelId":"ds41f-q2"}"#.utf8)) == nil,
                "failed instance reports no active model")
        require(QuitPolicy.activeModel(fromInstanceData: Data(#"{"state":"ready","modelId":"ds41f-mxfp4"}"#.utf8)) == "ds41f-mxfp4",
                "ready instance reports its modelId")
        require(QuitPolicy.activeModel(fromInstanceData: Data(#"{"state":"loading","modelId":"hy4-flash-q8"}"#.utf8)) == "hy4-flash-q8",
                "loading instance reports its modelId")
        require(QuitPolicy.activeModel(fromInstanceData: Data(#"{"state":"starting","modelId":""}"#.utf8)) == "a model",
                "starting instance without modelId falls back to generic active model label")
        require(QuitPolicy.activeModel(fromInstanceData: nil) == nil,
                "unreadable or missing /instance response fails open to nil")

        exit(failed == 0 ? 0 : 1)
    }
}
