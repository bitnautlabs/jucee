import Foundation

enum StartAtLoginStatus: Equatable {
    case enabled
    case needsApproval
    case notRegistered
}

enum StartAtLoginPolicy {

    struct Row: Equatable {
        let isOn: Bool
        let registers: Bool
    }

    static func row(for status: StartAtLoginStatus) -> Row {
        switch status {
        case .enabled:
            return Row(isOn: true, registers: false)
        case .needsApproval:
            return Row(isOn: false, registers: false)
        case .notRegistered:
            return Row(isOn: false, registers: true)
        }
    }

    static func clusterKeyURL(home: URL) -> URL {
        home.appendingPathComponent(".jucee/cluster.key")
    }

    static func shouldAutoRegister(
        arguments: [String],
        hasClusterKey: Bool,
        optedOut: Bool
    ) -> Bool {
        if optedOut { return false }
        return arguments.contains("--start-at-login") || hasClusterKey
    }
}
