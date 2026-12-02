import Foundation

enum AdoptedServerWatch {
    enum Outcome: Equatable {
        case stillRunning
        case cannotSignal
        case exited
    }

    static func outcome(succeeded: Bool, failure: Int32) -> Outcome {
        if succeeded { return .stillRunning }
        return failure == ESRCH ? .exited : .cannotSignal
    }
}

struct ServerRestartPolicy {
    static let cap: TimeInterval = 60
    static let healthyRunSeconds: TimeInterval = 60

    private(set) var attempts = 0

    mutating func nextDelay() -> TimeInterval {
        let delay = min(Self.cap, pow(2, Double(attempts)))
        attempts += 1
        return delay
    }

    mutating func ranFor(_ seconds: TimeInterval) {
        if seconds >= Self.healthyRunSeconds { attempts = 0 }
    }

    mutating func reset() {
        attempts = 0
    }
}
