import Foundation

final class FirstRun {
    static let shared = FirstRun()

    private(set) var isPending = false
    private var markerURL: URL?

    private init() {}

    func noteLaunch(
        home: URL,
        arguments: [String] = CommandLine.arguments,
        appleEventPropData: FourCharCode? = nil
    ) {
        markerURL = FirstRunPolicy.markerURL(home: home)
        guard FirstRunPolicy.shouldOpenWizardOnLaunch(
            home: home,
            arguments: arguments,
            appleEventPropData: appleEventPropData
        ) else { return }
        isPending = true
        ThunderboltSetup.shared.leaveOfferToSetup()
        ServerLauncher.shared.addStateListener { [weak self] in
            guard ServerLauncher.shared.state == .running,
                  let url = ServerLauncher.shared.consoleURL else { return }
            self?.consoleReady(url)
        }
    }

    private func writeMarker(_ url: URL) {
        let fm = FileManager.default
        try? fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !fm.fileExists(atPath: url.path) {
            fm.createFile(atPath: url.path, contents: Data())
        }
    }

    func markCompleted() {
        let marker = markerURL ?? FirstRunPolicy.markerURL(home: ServerLauncher.homeDirectory)
        writeMarker(marker)
    }

    private func consoleReady(_ url: URL) {
        guard isPending else { return }
        isPending = false
        ConsoleWindow.shared.openSetup(url)
    }
}
