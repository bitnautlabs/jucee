import Foundation

enum QuitSource: Equatable {
    case mainMenu
    case dock
    case statusMenu
    case programmatic
}

struct QuitPrompt: Equatable {
    let title: String
    let message: String
}

enum QuitAction: Equatable {
    case terminateImmediately
    case askKeepRunningOrQuit(QuitPrompt)
    case confirmQuitWithModel(QuitPrompt)
}

enum QuitPolicy {
    static let quitReasonKeyword: UInt32 = 0x7768793F
    static let senderPIDKeyword: UInt32 = 0x73706964
    static let logoutReason: UInt32 = 0x6C6F676F
    static let reallyLogoutReason: UInt32 = 0x726C676F
    static let restartReason: UInt32 = 0x72657374
    static let showRestartReason: UInt32 = 0x72727374
    static let shutdownReason: UInt32 = 0x73687574
    static let showShutdownReason: UInt32 = 0x7273646E
    static let quitAllReason: UInt32 = 0x71756961

    private static let systemQuitReasons: Set<UInt32> = [
        logoutReason,
        reallyLogoutReason,
        restartReason,
        showRestartReason,
        shutdownReason,
        showShutdownReason,
        quitAllReason,
    ]

    static func source(quitReason: UInt32?, senderBundleID: String?) -> QuitSource {
        if let quitReason, systemQuitReasons.contains(quitReason) {
            return .programmatic
        }
        if senderBundleID == "com.apple.dock" {
            return .dock
        }
        return .programmatic
    }

    static func activeModel(fromInstanceData data: Data?) -> String? {
        guard let data,
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rawState = object["state"] as? String else {
            return nil
        }
        let state = rawState.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !state.isEmpty, state != "off", state != "failed" else {
            return nil
        }
        if let modelId = object["modelId"] as? String {
            let trimmed = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { return trimmed }
        }
        return "a model"
    }

    static func decide(
        source: QuitSource,
        consoleOpen: Bool,
        serverRunning: Bool,
        loadedModel: String?,
        systemPoweringOff: Bool
    ) -> QuitAction {
        if systemPoweringOff || source == .programmatic || !serverRunning {
            return .terminateImmediately
        }
        let model = loadedModel?.trimmingCharacters(in: .whitespacesAndNewlines)
        let activeModel = (model?.isEmpty == false) ? model : nil

        switch source {
        case .mainMenu, .dock:
            if consoleOpen {
                let message: String
                if let activeModel {
                    message = "Closing the console window leaves Jucee in the menu bar so \(activeModel) and local apps keep working. Quitting stops the background service and unloads \(activeModel)."
                } else {
                    message = "Closing the console window leaves Jucee in the menu bar so your models and local apps stay ready. Quitting stops the background service."
                }
                return .askKeepRunningOrQuit(QuitPrompt(
                    title: "Keep Jucee running in the background?",
                    message: message
                ))
            }
            if let activeModel {
                return .confirmQuitWithModel(QuitPrompt(
                    title: "Quit Jucee?",
                    message: "\(activeModel) is currently running. Quitting Jucee will stop the background service and unload it."
                ))
            }
            return .terminateImmediately
        case .statusMenu:
            if let activeModel {
                return .confirmQuitWithModel(QuitPrompt(
                    title: "Quit Jucee?",
                    message: "\(activeModel) is currently running. Quitting Jucee will stop the background service and unload it."
                ))
            }
            return .terminateImmediately
        case .programmatic:
            return .terminateImmediately
        }
    }
}
