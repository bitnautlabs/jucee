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

    static func shouldAlertStartupFailure(
        waitingForInitialWindow: Bool,
        serverCrashed: Bool,
        crashCount: Int,
        hasHardFailure: Bool,
        alreadyPresented: Bool
    ) -> Bool {
        guard waitingForInitialWindow, serverCrashed, !alreadyPresented else { return false }
        return hasHardFailure || crashCount >= 2
    }

    static func startupFailureMessage(detail: String?) -> String {
        let trimmed = detail?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if !trimmed.isEmpty {
            return "\(trimmed)\n\nOpen the log for more details, or try starting Jucee again."
        }
        return "The background service stopped before Jucee could open. Open the log to see what went wrong, or try again."
    }

    struct BundledOmpFlags: Equatable {
        let disablePython: Bool
        let disableLSP: Bool
    }

    static func bundledOmpFlags(
        developerDir: String?,
        pathEntries: [String],
        isExecutable: (String) -> Bool,
        resolve: (String) -> String = resolvedPath
    ) -> BundledOmpFlags {
        let trimmed = developerDir?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let hasDevTools = !trimmed.isEmpty
            && isExecutable((trimmed as NSString).appendingPathComponent("usr/bin/python3"))
            && isExecutable((trimmed as NSString).appendingPathComponent("usr/bin/git"))
        if hasDevTools {
            return BundledOmpFlags(disablePython: false, disableLSP: false)
        }
        var hasNonShimPython = false
        for raw in pathEntries {
            var dir = raw
            while dir.count > 1 && dir.hasSuffix("/") { dir.removeLast() }
            if dir.isEmpty { continue }
            let candidate = (dir as NSString).appendingPathComponent("python3")
            guard isExecutable(candidate) else { continue }
            hasNonShimPython = resolve(candidate) != appleShimPython
            break
        }
        return BundledOmpFlags(disablePython: !hasNonShimPython, disableLSP: true)
    }

    static let appleShimPython = "/usr/bin/python3"

    static func resolvedPath(_ path: String) -> String {
        guard let resolved = realpath(path, nil) else { return path }
        defer { free(resolved) }
        return String(cString: resolved)
    }
}
