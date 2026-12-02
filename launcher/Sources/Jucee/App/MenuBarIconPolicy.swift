import AppKit
import Foundation

enum MenuBarIconStyle: Equatable {
    case markFilled
    case markStarting
    case markStopped
    case crashed
}

enum MenuBarIconPolicy {
    static func style(for state: LauncherState) -> MenuBarIconStyle {
        switch state {
        case .running:
            return .markFilled
        case .starting, .stopping:
            return .markStarting
        case .stopped:
            return .markStopped
        case .crashed:
            return .crashed
        }
    }
}
