import Foundation

enum FirstRunPolicy {
    static let markerName = ".setup-shown"
    static let loginItemProp: FourCharCode = 0x6C676974
    static let serviceItemProp: FourCharCode = 0x73766974

    static func markerURL(home: URL) -> URL {
        home.appendingPathComponent(".jucee").appendingPathComponent(markerName)
    }

    static func shouldOpenWizard(home: URL, fileManager: FileManager = .default) -> Bool {
        let stateDir = home.appendingPathComponent(".jucee")
        let hasModels = fileManager.fileExists(atPath: stateDir.appendingPathComponent("models.ini").path)
            || fileManager.fileExists(atPath: home.appendingPathComponent(".ds4/models.ini").path)
        if hasModels { return false }
        return !fileManager.fileExists(atPath: markerURL(home: home).path)
    }

    static func shouldOpenWizardOnLaunch(
        home: URL,
        arguments: [String],
        appleEventPropData: FourCharCode?,
        fileManager: FileManager = .default
    ) -> Bool {
        if arguments.contains("--background") { return false }
        if let prop = appleEventPropData,
           prop == loginItemProp || prop == serviceItemProp {
            return false
        }
        return shouldOpenWizard(home: home, fileManager: fileManager)
    }

    static func shouldOpenConsoleOnLaunch(
        arguments: [String],
        isDefaultLaunch: Bool,
        appleEventPropData: FourCharCode?,
        wizardPending: Bool
    ) -> Bool {
        if wizardPending { return false }
        if arguments.contains("--background") { return false }
        if !isDefaultLaunch { return false }
        if let prop = appleEventPropData,
           prop == loginItemProp || prop == serviceItemProp {
            return false
        }
        return true
    }
}
