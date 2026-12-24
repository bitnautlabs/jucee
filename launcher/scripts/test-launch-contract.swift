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
struct LaunchContractCheck {
    static func main() throws {
        let home = URL(fileURLWithPath: "/Users/tester")
        let resources = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("ds4-bundle-check-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: resources,
                                                withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: resources) }
        let bundlePlan = try requireNotNil(
            LaunchContract.plan(resourceURL: resources, env: [:], homeDirectory: home),
            "a packaged app must always resolve a plan"
        )

        try requireEqual(
            bundlePlan.arguments,
            ["--supervise", "--allow-control", "--host", "0.0.0.0", "--cors",
             "--models-dir", "/Users/tester/Models",
             "--dashboard-dir", resources.appendingPathComponent("console").path,
             "--downloader", resources.appendingPathComponent("download_model.sh").path,
             "--install-root", resources.deletingLastPathComponent()
                 .deletingLastPathComponent().deletingLastPathComponent().path,
             "--port", "47291"],
            "launch argv must match the contract exactly"
        )
        try requireEqual(bundlePlan.serverURL.path,
                         resources.appendingPathComponent("jucee-engine").path,
                         "the server rule is Bundle.main.resourceURL/jucee-engine")
        try requireEqual(bundlePlan.modelsDir.path, "/Users/tester/Models",
                         "models are ~/Models, the only large-file directory")

        let supervisorDir = resources.appendingPathComponent("supervisor")
        try FileManager.default.createDirectory(at: supervisorDir,
                                                withIntermediateDirectories: true)
        let supervisor = supervisorDir.appendingPathComponent("jucee-supervisor")
        try "#!/bin/sh\n".write(to: supervisor, atomically: true, encoding: .utf8)
        let scripted = try requireNotNil(
            LaunchContract.plan(resourceURL: resources, env: [:], homeDirectory: home),
            "a bundle carrying the supervisor must resolve a plan"
        )
        try requireEqual(scripted.serverURL.path, supervisor.path,
                         "the supervisor in the bundle is the program that runs")
        try requireEqual(
            scripted.arguments,
            ["--supervise", "--allow-control", "--host", "0.0.0.0", "--cors",
             "--models-dir", "/Users/tester/Models",
             "--dashboard-dir", resources.appendingPathComponent("console").path,
             "--downloader", resources.appendingPathComponent("download_model.sh").path,
             "--install-root", resources.deletingLastPathComponent()
                 .deletingLastPathComponent().deletingLastPathComponent().path,
             "--port", "47291"],
            "the same contract, flag for flag, with no script ahead of it"
        )

        try requireEqual(
            bundlePlan.installRoot?.path,
            resources.deletingLastPathComponent()
                .deletingLastPathComponent().deletingLastPathComponent().path,
            "an update is unpacked into the directory holding the bundle"
        )
        try require(bundlePlan.appBundleURL == nil,
                    "a bundle with no zip inside it has nothing to hand out")
        try require(!bundlePlan.arguments.contains("--app-bundle"),
                    "and says nothing it cannot back up")
        let appDir = resources.appendingPathComponent("app")
        try FileManager.default.createDirectory(at: appDir, withIntermediateDirectories: true)
        let zip = appDir.appendingPathComponent("Jucee.app.zip")
        try "PK".write(to: zip, atomically: true, encoding: .utf8)
        let sharing = try requireNotNil(
            LaunchContract.plan(resourceURL: resources, env: [:], homeDirectory: home),
            "a bundle that carries the app it came from resolves a plan"
        )
        try requireEqual(sharing.appBundleURL?.path, zip.path,
                         "the zip inside the bundle is what it hands out")
        let zipIndex = try requireNotNil(sharing.arguments.firstIndex(of: "--app-bundle"),
                                         "--app-bundle has a value")
        try requireEqual(sharing.arguments[zipIndex + 1], zip.path,
                         "--app-bundle points at the zip")

        let engineResources = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("ds4-engine-check-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: engineResources.appendingPathComponent("metal"),
            withIntermediateDirectories: true)
        try "// shader".write(
            to: engineResources.appendingPathComponent("metal/core_flash_attn.metal"),
            atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: engineResources) }

        let enginePlan = try requireNotNil(
            LaunchContract.plan(resourceURL: engineResources, env: [:], homeDirectory: home),
            "a bundle with shaders resolves a plan"
        )
        try require(enginePlan.arguments.contains("--chdir"),
                    "a bundle carrying metal/ must launch with --chdir")
        let chdirIndex = try requireNotNil(enginePlan.arguments.firstIndex(of: "--chdir"),
                                           "--chdir has a value")
        try requireEqual(enginePlan.arguments[chdirIndex + 1], engineResources.path,
                         "--chdir points at the directory holding metal/")
        try require(enginePlan.arguments.contains("--models-dir"),
                    "and the rest of the argv is unchanged")

        try require(!bundlePlan.arguments.contains("--chdir"),
                    "no metal/ in the bundle means no --chdir at all")

        let overridden = try requireNotNil(
            LaunchContract.plan(
                resourceURL: resources,
                env: [LaunchContract.serverOverrideEnv: "~/engine/ds4-server"],
                homeDirectory: home
            ),
            "DS4_SERVER must resolve"
        )
        try requireEqual(overridden.serverURL.path, home.appendingPathComponent("engine/ds4-server").path,
                         "DS4_SERVER is a dev override and wins over the bundle")

        let noBundle = try requireNotNil(
            LaunchContract.plan(resourceURL: nil,
                                env: [LaunchContract.serverOverrideEnv: "/tmp/ds4-server"],
                                homeDirectory: home),
            "swift run + DS4_SERVER has no bundle but must resolve"
        )
        try require(noBundle.consoleDir == nil && noBundle.downloaderURL == nil,
                    "without a bundle the app names no console/downloader — the server's own discovery stays for developers")
        try requireEqual(noBundle.arguments,
                         ["--supervise", "--allow-control", "--host", "0.0.0.0",
                          "--cors",
                          "--models-dir", "/Users/tester/Models",
                          "--port", "47291"],
                         "a dev launch omits the flags it cannot name, everything else is identical")

        try require(LaunchContract.plan(resourceURL: nil, env: [:], homeDirectory: home) == nil,
                    "no bundle and no override is no server — the app must say so, not guess a repo")

        let devPort = try requireNotNil(
            LaunchContract.plan(resourceURL: resources,
                                env: [LaunchContract.portOverrideEnv: "8123"],
                                homeDirectory: home),
            "DS4_PORT must resolve"
        )
        try requireEqual(devPort.arguments.suffix(2), ["--port", "8123"], "DS4_PORT sets --port")
        let garbagePort = try requireNotNil(
            LaunchContract.plan(resourceURL: resources,
                                env: [LaunchContract.portOverrideEnv: "nope"],
                                homeDirectory: home),
            "a broken DS4_PORT must fall back, not fail"
        )
        try requireEqual(garbagePort.port, 47291, "an unparseable DS4_PORT falls back to the default, 47291")
        let stored = try requireNotNil(
            LaunchContract.plan(resourceURL: resources, env: [:], homeDirectory: home, storedPort: 8000),
            "a stored port must make a plan"
        )
        try requireEqual(stored.arguments.suffix(2), ["--port", "8000"], "the stored port is the --port")
        let storedOverridden = try requireNotNil(
            LaunchContract.plan(resourceURL: resources, env: [LaunchContract.portOverrideEnv: "8123"],
                                homeDirectory: home, storedPort: 8000),
            "an override over a stored port must make a plan"
        )
        try requireEqual(storedOverridden.port, 8123, "DS4_PORT still wins over the stored port")

        let url = try requireNotNil(
            LaunchContract.consoleURL(fromLine:
                "ds4-server: console http://127.0.0.1:8000/  (/Applications/DS4.app/Contents/Resources/console)"),
            "the contract's console line must parse"
        )
        try requireEqual(url.absoluteString, "http://127.0.0.1:8000/",
                         "the app opens exactly the address the line names")

        let boundEvery = try requireNotNil(
            LaunchContract.consoleURL(fromLine:
                "ds4-server: console http://0.0.0.0:8000/  (/x)"),
            "a 0.0.0.0 bind line must still parse"
        )
        try requireEqual(boundEvery.absoluteString, "http://127.0.0.1:8000/",
                         "0.0.0.0 is a bind address, not a place to point a browser")

        try require(LaunchContract.consoleURL(fromLine:
            "ds4-server: supervisor on http://127.0.0.1:8000  registry=/x/models.ini  models=(none)") == nil,
            "only the console line is the console line")
        try require(LaunchContract.consoleURL(fromLine:
            "12:04:31 ds4-server: console http://127.0.0.1:8000/  (/x)") == nil,
            "a timestamped line is not the supervisor's bare line")
        try require(LaunchContract.consoleURL(fromLine:
            "ds4-server: console https://127.0.0.1:8000/  (/x)") == nil,
            "the console is http")
        try require(LaunchContract.consoleURL(fromLine:
            "ds4-server: console 4000") == nil,
            "not-a-url after the prefix is not the line")

        try require(LaunchContract.isNoConsoleLine(
            "ds4-server: no console found. Run `make install-console`, or pass --dashboard-dir DIR, or set DS4_DASHBOARD."),
            "the bundle-without-console complaint must be recognizable")
        try require(!LaunchContract.isNoConsoleLine(
            "warning: ds4-server: no console found."),
            "same strictness as the console line: a bare prefix match")

        try requireEqual(
            LaunchContract.serverMessage(fromLine:
                "0919 22:26:33 ds4-server: --dashboard-dir is not a directory: /App/Contents/Resources/console: No such file or directory") ?? "",
            "--dashboard-dir is not a directory: /App/Contents/Resources/console: No such file or directory",
            "a timestamped fatal line still yields its reason")
        try requireEqual(
            LaunchContract.serverMessage(fromLine:
                "ds4-server: failed to listen on 127.0.0.1:8000: Address already in use") ?? "",
            "failed to listen on 127.0.0.1:8000: Address already in use",
            "a bare fatal line yields its reason")
        try require(LaunchContract.serverMessage(fromLine:
            "ds4-server: console http://127.0.0.1:8000/  (/x)") == nil,
            "the console line is a success, not a failure reason")
        try require(LaunchContract.serverMessage(fromLine:
            "some engine noise about tokens") == nil,
            "lines that are not the server talking to us are ignored")

        try require(LaunchContract.isDS4Server(commandLine:
            "/Applications/DS4.app/Contents/Resources/ds4-server --supervise --port 8000"),
            "the bundled supervisor is ours to adopt")
        try require(LaunchContract.isDS4Server(commandLine: "/opt/src/engine/ds4-server --port 8000"),
            "a dev-tree supervisor is still a ds4-server")
        try require(!LaunchContract.isDS4Server(commandLine: "/opt/bridge --serve"),
            "adoption must not take ownership of whatever holds the port")
        try require(!LaunchContract.isDS4Server(commandLine: "/usr/bin/my-ds4-server-old"),
            "a basename that merely contains ds4-server is not ds4-server")
        try require(!LaunchContract.isDS4Server(commandLine: "/opt/my-ds4-supervisor-old --supervise"),
            "a path that merely mentions ds4-supervisor is not ours either")
        try require(LaunchContract.isDS4Server(commandLine:
            "/Applications/Jucee.app/Contents/Resources/supervisor/jucee-supervisor --supervise"),
            "the bundled supervisor, which is a program of its own, is ours to adopt")
        try require(!LaunchContract.isDS4Server(commandLine: "/opt/my-jucee-supervisor-old --supervise"),
            "a path that merely mentions jucee-supervisor is not ours")
        try require(LaunchContract.isDS4Server(commandLine:
            "/Applications/Jucee.app/Contents/Resources/supervisor/ds4-supervisor --supervise"),
            "the previous build's supervisor, under its old name, is still ours to adopt")
        try require(LaunchContract.isDS4Server(commandLine:
            "/Applications/Jucee.app/Contents/Resources/jucee-engine --port 8000"),
            "the renamed engine binary is ours to adopt")
        try require(!LaunchContract.isDS4Server(commandLine: "/usr/bin/my-jucee-engine-old"),
            "a basename that merely contains jucee-engine is not jucee-engine")
        try requireNotNil(
            LaunchContract.consoleURL(fromLine:
                "jucee-supervisor: console http://127.0.0.1:47291/  (/Applications/Jucee.app/Contents/Resources/console)"),
            "the new supervisor console line must parse")
        try require(LaunchContract.isNoConsoleLine("jucee-supervisor: no console found"),
            "the new supervisor no-console line must be recognizable")
        try requireEqual(
            LaunchContract.serverMessage(fromLine:
                "jucee-supervisor: port 47291 is taken by foo") ?? "",
            "port 47291 is taken by foo",
            "the new supervisor fatal line yields its reason")
        try requireEqual(
            LaunchContract.serverMessage(fromLine:
                "jucee-engine: failed to listen on 127.0.0.1:47291: Address already in use") ?? "",
            "failed to listen on 127.0.0.1:47291: Address already in use",
            "a jucee-engine fatal line yields its reason")
        try require(!LaunchContract.buildIsOurs(reported: "ds4-supervisor-6c49b7e6f",
                                                appVersion: "1d20ab4fb-caa3d9cf3"),
                    "and, being another build, it is the one to replace")

        try require(LaunchContract.buildIsOurs(reported: "jucee-supervisor-caa3d9cf3",
                                                appVersion: "1d20ab4fb-caa3d9cf3"),
                    "the supervisor from this bundle is the one to keep")
        try require(!LaunchContract.buildIsOurs(reported: "ds4-supervisor-6c49b7e6f",
                                                appVersion: "1d20ab4fb-caa3d9cf3"),
                    "one from the previous install is not")
        try require(LaunchContract.buildIsOurs(reported: "ds4-supervisor-anything",
                                               appVersion: ""),
                    "and an unknown version is not a reason to kill a working server")

        try requireEqual(LaunchContract.buildCommitInfoKey, "JuceeBuildCommit",
                         "the Info.plist build commit key must match launcher/Makefile")

        let releaseInfo: [String: Any] = [
            "CFBundleShortVersionString": "v0.1.0",
            "JuceeBuildCommit": "1a7670d23"
        ]
        let releaseCommit = LaunchContract.bundleBuildCommit(infoDictionary: releaseInfo)
        try requireEqual(releaseCommit, "1a7670d23",
                         "a release bundle identifies its supervisor by JuceeBuildCommit, not the release tag")
        try require(LaunchContract.buildIsOurs(reported: "jucee-supervisor-1a7670d23",
                                               appVersion: releaseCommit),
                    "a release bundle adopts its own commit's supervisor")
        try require(!LaunchContract.buildIsOurs(reported: "jucee-supervisor-999999999",
                                                appVersion: releaseCommit),
                    "a release bundle replaces a supervisor from another commit even under the same tag")

        let abReleaseInfo: [String: Any] = [
            "CFBundleShortVersionString": "v0.1.0",
            LaunchContract.buildCommitInfoKey: "1d20ab4fb-caa3d9cf3"
        ]
        let abCommit = LaunchContract.bundleBuildCommit(infoDictionary: abReleaseInfo)
        try require(LaunchContract.buildIsOurs(reported: "jucee-supervisor-caa3d9cf3",
                                               appVersion: abCommit),
                    "an A/B release bundle matches its app half commit")
        try require(!LaunchContract.buildIsOurs(reported: "jucee-supervisor-1d20ab4fb",
                                                appVersion: abCommit),
                    "an A/B release bundle rejects a supervisor from the engine half")

        try requireEqual(
            LaunchContract.bundleBuildCommit(infoDictionary: ["CFBundleShortVersionString": "caa3d9cf3"]),
            "caa3d9cf3",
            "a bundle without JuceeBuildCommit falls back to CFBundleShortVersionString")
        try requireEqual(
            LaunchContract.bundleBuildCommit(infoDictionary: [
                "CFBundleShortVersionString": "caa3d9cf3",
                LaunchContract.buildCommitInfoKey: ""
            ]),
            "caa3d9cf3",
            "an empty JuceeBuildCommit falls back to CFBundleShortVersionString")
        try requireEqual(
            LaunchContract.bundleBuildCommit(infoDictionary: [
                "CFBundleShortVersionString": "caa3d9cf3",
                LaunchContract.buildCommitInfoKey: 123
            ]),
            "caa3d9cf3",
            "a non-string JuceeBuildCommit falls back to CFBundleShortVersionString")
        try requireEqual(
            LaunchContract.bundleBuildCommit(infoDictionary: nil),
            "",
            "missing bundle info yields an empty commit")
        try requireEqual(
            LaunchContract.bundleBuildCommit(infoDictionary: [:]),
            "",
            "empty bundle info yields an empty commit")

        print("✓ launch contract: argv, resolution, console line, adoption, build — all match APP_BUNDLE.md")
    }

    private static func requireNotNil<T>(_ value: T?, _ message: String) throws -> T {
        guard let value else { throw CheckError.failed(message) }
        return value
    }
}
