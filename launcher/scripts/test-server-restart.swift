import Foundation

private enum CheckError: Error, CustomStringConvertible {
    case failed(String)
    var description: String {
        switch self {
        case .failed(let message): return message
        }
    }
}

private func require(_ condition: @autoclosure () -> Bool, _ message: String) throws {
    if !condition() { throw CheckError.failed(message) }
}

@main
struct ServerRestartPolicyCheck {
    static func main() throws {
        var policy = ServerRestartPolicy()
        let first = policy.nextDelay()
        _ = first

        var many = ServerRestartPolicy()
        var delays: [TimeInterval] = []
        for _ in 0..<8 { delays.append(many.nextDelay()) }
        try require(delays.last == ServerRestartPolicy.cap,
                    "a crash loop stops growing at a minute, got \(delays)")
        try require(delays.allSatisfy { $0 >= 1 }, "and never spins, got \(delays)")

        var afterRun = ServerRestartPolicy()
        _ = afterRun.nextDelay()
        _ = afterRun.nextDelay()
        afterRun.ranFor(ServerRestartPolicy.healthyRunSeconds)
        try require(afterRun.attempts == 0 && afterRun.nextDelay() == 1,
                    "a run that lasted starts the count over, attempts \(afterRun.attempts)")

        var shortRun = ServerRestartPolicy()
        _ = shortRun.nextDelay()
        _ = shortRun.nextDelay()
        shortRun.ranFor(5)
        try require(shortRun.attempts == 2 && shortRun.nextDelay() == 4,
                    "a run that died at once does not, attempts \(shortRun.attempts)")

        try require(AdoptedServerWatch.outcome(succeeded: true, failure: 0)
                    == .stillRunning, "a delivered signal means still running")
        try require(AdoptedServerWatch.outcome(succeeded: false, failure: ESRCH)
                    == .exited, "ESRCH means gone, and is the only exit")
        try require(AdoptedServerWatch.outcome(succeeded: false, failure: EPERM)
                    == .cannotSignal, "EPERM is not an exit")

        print("✓ server restart policy: capped, never spinning, reset by a run that lasted, "
            + "and a kill's three meanings told apart")
    }
}
