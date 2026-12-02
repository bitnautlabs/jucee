import AppKit

func ticks(in mode: RunLoop.Mode, of make: (@escaping (Timer) -> Void) -> Timer) -> Int {
    var count = 0
    let timer = make { _ in count += 1 }
    let until = Date(timeIntervalSinceNow: 0.5)
    while Date() < until {
        _ = RunLoop.main.run(mode: mode, before: until)
    }
    timer.invalidate()
    return count
}

@main
struct WatchCheck {
    static func main() {
        _ = NSApplication.shared
        var failed = 0
        func require(_ ok: Bool, _ what: String) {
            print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
            if !ok { failed += 1 }
        }

        let watch = { (block: @escaping (Timer) -> Void) in Watch.every(0.02, block) }
        let old = { (block: @escaping (Timer) -> Void) in
            Timer.scheduledTimer(withTimeInterval: 0.02, repeats: true, block: block)
        }

        require(ticks(in: .default, of: watch) >= 5,
                "the watch fires while nothing is showing")
        require(ticks(in: .modalPanel, of: watch) >= 5,
                "and while a window is modal, as the Thunderbolt setup was on the Mac mini")
        require(ticks(in: .eventTracking, of: watch) >= 5,
                "and while a menu is held open")
        require(ticks(in: .modalPanel, of: old) == 0,
                "a timer made the old way stops under a modal window, so this check can tell")

        print(failed == 0 ? "watch: ok" : "watch: \(failed) failed")
        exit(failed == 0 ? 0 : 1)
    }
}
