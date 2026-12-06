import AppKit

@main
struct JuceeLauncherApp {
    static func main() {
        if CommandLine.arguments.dropFirst().contains("--version") {
            let version = (Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String) ?? "dev"
            print(version)
            exit(0)
        }
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        app.run()
    }
}
