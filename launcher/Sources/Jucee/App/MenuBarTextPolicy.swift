import Foundation

enum MenuBarStateLabel: Equatable {
    case inactive
    case starting
    case running
    case stopping
    case crashed
}

enum MenuBarTextPolicy {
    static func label(for state: LauncherState) -> MenuBarStateLabel {
        switch state {
        case .stopped: return .inactive
        case .starting: return .starting
        case .running: return .running
        case .stopping: return .stopping
        case .crashed: return .crashed
        }
    }

    static func text(for label: MenuBarStateLabel, console: String?) -> String {
        switch label {
        case .inactive: return "Inactive"
        case .starting: return "Starting…"
        case .stopping: return "Stopping…"
        case .crashed: return "Crashed"
        case .running: return console.map { "Running — \($0)" } ?? "Running"
        }
    }

    static func showsStart(_ state: LauncherState) -> Bool {
        switch state {
        case .stopped, .crashed: return true
        case .starting, .running, .stopping: return false
        }
    }

    static func showsStop(_ state: LauncherState) -> Bool {
        switch state {
        case .starting, .running, .stopping: return true
        case .stopped, .crashed: return false
        }
    }

    static func showsConsole(_ state: LauncherState, consoleReady: Bool) -> Bool {
        state == .running && consoleReady
    }
}
