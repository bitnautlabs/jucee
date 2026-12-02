import Foundation

enum MoveToApplicationsDecision: Equatable {
    case skip
    case offer(destinationDirectory: URL)
}

enum MoveToApplicationsPolicy {
    static func isTranslocated(_ bundleURL: URL) -> Bool {
        bundleURL.standardizedFileURL.path.contains("/AppTranslocation/")
    }

    static func isInApplicationsFolder(
        _ bundleURL: URL,
        systemApplications: URL = URL(fileURLWithPath: "/Applications"),
        userApplications: URL
    ) -> Bool {
        let bundlePath = bundleURL.resolvingSymlinksInPath().standardizedFileURL.path
        for root in [systemApplications, userApplications] {
            let rootPath = root.resolvingSymlinksInPath().standardizedFileURL.path
            let prefix = rootPath.hasSuffix("/") ? rootPath : rootPath + "/"
            if bundlePath.hasPrefix(prefix) {
                return true
            }
        }
        return false
    }

    static func isDevelopmentCheckout(_ bundleURL: URL, fileManager: FileManager = .default) -> Bool {
        let parent = bundleURL.standardizedFileURL.deletingLastPathComponent()
        return fileManager.fileExists(atPath: parent.appendingPathComponent("Package.swift").path)
    }

    static func decide(
        bundleURL: URL,
        home: URL,
        arguments: [String],
        appleEventPropData: OSType?,
        systemApplications: URL = URL(fileURLWithPath: "/Applications"),
        systemWritable: Bool? = nil,
        fileManager: FileManager = .default
    ) -> MoveToApplicationsDecision {
        guard bundleURL.pathExtension == "app" else { return .skip }
        if arguments.contains("--background") || appleEventPropData == FirstRunPolicy.loginItemProp {
            return .skip
        }
        let userApplications = home.appendingPathComponent("Applications")
        if isInApplicationsFolder(bundleURL, systemApplications: systemApplications, userApplications: userApplications) {
            return .skip
        }
        if isDevelopmentCheckout(bundleURL, fileManager: fileManager) {
            return .skip
        }
        let canWriteSystem = systemWritable ?? fileManager.isWritableFile(atPath: systemApplications.path)
        return .offer(destinationDirectory: canWriteSystem ? systemApplications : userApplications)
    }

    static func installBundle(
        from sourceURL: URL,
        into destinationDirectory: URL,
        removeSource: Bool,
        copy: (URL, URL) throws -> Void,
        clearQuarantine: (URL) -> Void,
        fileManager: FileManager = .default
    ) throws -> URL {
        try fileManager.createDirectory(at: destinationDirectory, withIntermediateDirectories: true)
        let bundleName = sourceURL.lastPathComponent
        let pid = ProcessInfo.processInfo.processIdentifier
        let stagedURL = destinationDirectory.appendingPathComponent(".\(bundleName).installing.\(pid)")
        let backupURL = destinationDirectory.appendingPathComponent(".\(bundleName).prev.\(pid)")
        let destinationURL = destinationDirectory.appendingPathComponent(bundleName)

        try? fileManager.removeItem(at: stagedURL)
        try? fileManager.removeItem(at: backupURL)

        do {
            try copy(sourceURL, stagedURL)
        } catch {
            try? fileManager.removeItem(at: stagedURL)
            throw error
        }

        clearQuarantine(stagedURL)

        let hadExisting = fileManager.fileExists(atPath: destinationURL.path)
        do {
            if hadExisting {
                try fileManager.moveItem(at: destinationURL, to: backupURL)
            }
            try fileManager.moveItem(at: stagedURL, to: destinationURL)
            if hadExisting {
                try? fileManager.removeItem(at: backupURL)
            }
        } catch {
            if hadExisting, !fileManager.fileExists(atPath: destinationURL.path),
               fileManager.fileExists(atPath: backupURL.path) {
                try? fileManager.moveItem(at: backupURL, to: destinationURL)
            }
            try? fileManager.removeItem(at: stagedURL)
            throw error
        }

        if removeSource, !isTranslocated(sourceURL) {
            var trashed: NSURL?
            if (try? fileManager.trashItem(at: sourceURL, resultingItemURL: &trashed)) == nil {
                try? fileManager.removeItem(at: sourceURL)
            }
        }

        return destinationURL
    }

    static func shellSingleQuoted(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}
