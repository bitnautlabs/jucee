import Foundation

@main
struct MoveToApplicationsCheck {
    static func main() {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("jucee-move-apps-\(UUID().uuidString)")
        defer { try? fm.removeItem(at: root) }
        var failed = 0
        func require(_ ok: Bool, _ what: String) {
            print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
            if !ok { failed += 1 }
        }

        let sysApps = root.appendingPathComponent("Applications")
        let home = root.appendingPathComponent("home")
        let userApps = home.appendingPathComponent("Applications")
        let downloads = home.appendingPathComponent("Downloads")
        let checkout = root.appendingPathComponent("repo/launcher")
        try? fm.createDirectory(at: sysApps, withIntermediateDirectories: true)
        try? fm.createDirectory(at: downloads, withIntermediateDirectories: true)
        try? fm.createDirectory(at: checkout, withIntermediateDirectories: true)
        fm.createFile(atPath: checkout.appendingPathComponent("Package.swift").path, contents: Data())

        let installedSys = sysApps.appendingPathComponent("Jucee.app")
        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: installedSys,
                home: home,
                arguments: [installedSys.path],
                appleEventPropData: nil,
                systemApplications: sysApps,
                systemWritable: true
            ) == .skip,
            "an app already in /Applications is never prompted"
        )

        let installedNested = sysApps.appendingPathComponent("AI/Jucee.app")
        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: installedNested,
                home: home,
                arguments: [installedNested.path],
                appleEventPropData: nil,
                systemApplications: sysApps,
                systemWritable: true
            ) == .skip,
            "an app nested under /Applications is never prompted"
        )

        let installedUser = userApps.appendingPathComponent("Jucee.app")
        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: installedUser,
                home: home,
                arguments: [installedUser.path],
                appleEventPropData: nil,
                systemApplications: sysApps,
                systemWritable: true
            ) == .skip,
            "an app already in ~/Applications is never prompted"
        )

        let nonBundle = root.appendingPathComponent("build/release/Jucee")
        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: nonBundle,
                home: home,
                arguments: [nonBundle.path],
                appleEventPropData: nil,
                systemApplications: sysApps,
                systemWritable: true
            ) == .skip,
            "a bare swift-run executable is never prompted"
        )

        let devApp = checkout.appendingPathComponent("Jucee.app")
        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: devApp,
                home: home,
                arguments: [devApp.path],
                appleEventPropData: nil,
                systemApplications: sysApps,
                systemWritable: true
            ) == .skip,
            "a Jucee.app next to Package.swift in a dev checkout is never prompted"
        )

        let downloadsApp = downloads.appendingPathComponent("Jucee.app")
        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: downloadsApp,
                home: home,
                arguments: [downloadsApp.path, "--background"],
                appleEventPropData: nil,
                systemApplications: sysApps,
                systemWritable: true
            ) == .skip,
            "a --background launch outside /Applications never shows a modal prompt"
        )

        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: downloadsApp,
                home: home,
                arguments: [downloadsApp.path],
                appleEventPropData: FirstRunPolicy.loginItemProp,
                systemApplications: sysApps,
                systemWritable: true
            ) == .skip,
            "a login-item launch outside /Applications never shows a modal prompt"
        )

        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: downloadsApp,
                home: home,
                arguments: [downloadsApp.path],
                appleEventPropData: nil,
                systemApplications: sysApps,
                systemWritable: true
            ) == .offer(destinationDirectory: sysApps),
            "launching from ~/Downloads offers to move to /Applications when writable"
        )

        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: downloadsApp,
                home: home,
                arguments: [downloadsApp.path],
                appleEventPropData: nil,
                systemApplications: sysApps,
                systemWritable: false
            ) == .offer(destinationDirectory: userApps),
            "when /Applications is not writable, falls back to ~/Applications"
        )

        let translocated = URL(fileURLWithPath: "/private/var/folders/ab/cd/T/AppTranslocation/1234/d/Jucee.app")
        require(
            MoveToApplicationsPolicy.isTranslocated(translocated)
                && MoveToApplicationsPolicy.decide(
                    bundleURL: translocated,
                    home: home,
                    arguments: [translocated.path],
                    appleEventPropData: nil,
                    systemApplications: sysApps,
                    systemWritable: true
                ) == .offer(destinationDirectory: sysApps),
            "an AppTranslocation launch is detected and offered to move to /Applications"
        )

        let dmgApp = URL(fileURLWithPath: "/Volumes/Jucee/Jucee.app")
        require(
            MoveToApplicationsPolicy.decide(
                bundleURL: dmgApp,
                home: home,
                arguments: [dmgApp.path],
                appleEventPropData: nil,
                systemApplications: sysApps,
                systemWritable: true
            ) == .offer(destinationDirectory: sysApps),
            "launching directly from a mounted DMG offers to move to /Applications"
        )

        let srcBundle = downloads.appendingPathComponent("Jucee.app")
        try? fm.createDirectory(at: srcBundle.appendingPathComponent("Contents"), withIntermediateDirectories: true)
        fm.createFile(atPath: srcBundle.appendingPathComponent("Contents/marker").path, contents: Data("new".utf8))

        let existingDest = sysApps.appendingPathComponent("Jucee.app")
        try? fm.createDirectory(at: existingDest.appendingPathComponent("Contents"), withIntermediateDirectories: true)
        fm.createFile(atPath: existingDest.appendingPathComponent("Contents/marker").path, contents: Data("old".utf8))

        var quarantineCleared: URL?
        do {
            _ = try MoveToApplicationsPolicy.installBundle(
                from: srcBundle,
                into: sysApps,
                removeSource: false,
                copy: { _, _ in throw NSError(domain: "test", code: 1) },
                clearQuarantine: { quarantineCleared = $0 }
            )
            require(false, "a failed copy must throw")
        } catch {
            let stillOld = (try? String(contentsOf: existingDest.appendingPathComponent("Contents/marker"), encoding: .utf8)) == "old"
            let leftovers = (try? fm.contentsOfDirectory(atPath: sysApps.path))?.filter { $0.hasPrefix(".Jucee.app.") } ?? []
            require(stillOld && leftovers.isEmpty && quarantineCleared == nil,
                    "a failed copy leaves an existing /Applications/Jucee.app intact and cleans up staging")
        }

        do {
            let installed = try MoveToApplicationsPolicy.installBundle(
                from: srcBundle,
                into: sysApps,
                removeSource: true,
                copy: { src, dst in try fm.copyItem(at: src, to: dst) },
                clearQuarantine: { quarantineCleared = $0 }
            )
            let isNew = (try? String(contentsOf: installed.appendingPathComponent("Contents/marker"), encoding: .utf8)) == "new"
            let leftovers = (try? fm.contentsOfDirectory(atPath: sysApps.path))?.filter { $0.hasPrefix(".Jucee.app.") } ?? []
            require(
                installed.standardizedFileURL == existingDest.standardizedFileURL
                    && isNew
                    && quarantineCleared != nil
                    && leftovers.isEmpty
                    && !fm.fileExists(atPath: srcBundle.path),
                "installing replaces an existing bundle atomically, clears quarantine, cleans staging, and removes writable source"
            )
        } catch {
            require(false, "installing valid bundle threw: \(error)")
        }

        let roSrc = root.appendingPathComponent("readonly/Jucee.app")
        try? fm.createDirectory(at: roSrc.appendingPathComponent("Contents"), withIntermediateDirectories: true)
        fm.createFile(atPath: roSrc.appendingPathComponent("Contents/marker").path, contents: Data("ro".utf8))
        let userDestDir = home.appendingPathComponent("UserAppsNew")
        do {
            let installed = try MoveToApplicationsPolicy.installBundle(
                from: roSrc,
                into: userDestDir,
                removeSource: false,
                copy: { src, dst in try fm.copyItem(at: src, to: dst) },
                clearQuarantine: { _ in }
            )
            let ok = (try? String(contentsOf: installed.appendingPathComponent("Contents/marker"), encoding: .utf8)) == "ro"
                && fm.fileExists(atPath: roSrc.path)
            require(ok, "installing creates ~/Applications if missing and leaves non-removable sources untouched")
        } catch {
            require(false, "installing to new ~/Applications threw: \(error)")
        }

        require(
            MoveToApplicationsPolicy.shellSingleQuoted("/Applications/Bob's Jucee.app") == "'/Applications/Bob'\\''s Jucee.app'",
            "shell quoting escapes spaces and apostrophes safely"
        )

        if failed > 0 {
            fputs("move-to-applications: \(failed) failed\n", stderr)
            exit(1)
        }
        print("move-to-applications: ok")
    }
}
