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

private func requireEqual<T: Equatable>(_ actual: T, _ expected: T, _ message: String) throws {
    if actual != expected {
        throw CheckError.failed("\(message): expected \(expected), got \(actual)")
    }
}

@main
struct MenuBarTextCheck {
    static func main() throws {
        try require(MenuBarTextPolicy.showsStart(.stopped), "an inactive server offers Start")
        try require(MenuBarTextPolicy.showsStart(.crashed), "a crashed server offers Start")
        try require(!MenuBarTextPolicy.showsStart(.running),
                    "a running server does not offer Start")
        try require(!MenuBarTextPolicy.showsStart(.starting),
                    "a starting server does not offer Start")
        try require(!MenuBarTextPolicy.showsStart(.stopping),
                    "a stopping server does not offer Start")

        try require(MenuBarTextPolicy.showsStop(.running), "a running server offers Stop")
        try require(MenuBarTextPolicy.showsStop(.starting), "a starting server can be stopped")
        try require(!MenuBarTextPolicy.showsStop(.stopped),
                    "an inactive server does not offer Stop")
        try require(!MenuBarTextPolicy.showsStop(.crashed),
                    "a crashed server does not offer Stop")

        try require(MenuBarTextPolicy.showsConsole(.running, consoleReady: true),
                    "a running server with a console offers it")
        try require(!MenuBarTextPolicy.showsConsole(.running, consoleReady: false),
                    "no console address, no Open Console")
        try require(!MenuBarTextPolicy.showsConsole(.stopped, consoleReady: true),
                    "an inactive server never offers a console, whatever a stale URL says")

        try requireEqual(MenuBarTextPolicy.text(for: .running, console: "127.0.0.1:47291"),
                         "Running · 127.0.0.1:47291",
                         "running text pairs state and address with a middle dot")
        try requireEqual(MenuBarTextPolicy.text(for: .running, console: nil),
                         "Running",
                         "running text omits separator when console URL is absent")
        for label in [MenuBarStateLabel.inactive, .starting, .running, .stopping, .crashed] {
            let rendered = MenuBarTextPolicy.text(for: label, console: "127.0.0.1:47291")
            try require(!rendered.contains("\u{2014}"),
                        "menu bar status text contains no em dash: \(rendered)")
        }

        print("✓ menu bar: only the rows a state can honour, and exactly one when it is idle")
    }
}
