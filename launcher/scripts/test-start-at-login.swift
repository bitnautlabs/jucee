import Foundation

@main
struct StartAtLoginCheck {
    static func main() {
        var failures = 0
        func check(_ name: String, _ condition: Bool, _ extra: String = "") {
            if condition {
                print("  ok    \(name)")
            } else {
                failures += 1
                print("  FAIL  \(name)\(extra.isEmpty ? "" : "  \(extra)")")
            }
        }

        let enabled = StartAtLoginPolicy.row(for: .enabled)
        check("an approved login item reads as on", enabled.isOn == true)
        check("and the press removes it", enabled.registers == false)

        let pending = StartAtLoginPolicy.row(for: .needsApproval)
        check("a pending approval does not read as on", pending.isOn == false,
              String(describing: pending))
        check("and the press takes the request back", pending.registers == false)

        let off = StartAtLoginPolicy.row(for: .notRegistered)
        check("an unregistered item reads as off", off.isOn == false)
        check("and the press registers it", off.registers == true)

        if failures > 0 {
            print("start-at-login: \(failures) failed")
            exit(1)
        }
        print("start-at-login: ok")
    }
}
