import Foundation

enum PortSetting {
    static func url(home: URL) -> URL {
        home.appendingPathComponent(".jucee/port")
    }

    static func read(home: URL) -> Int? {
        guard let text = try? String(contentsOf: url(home: home), encoding: .utf8),
              let port = Int(text.trimmingCharacters(in: .whitespacesAndNewlines)),
              (1...65535).contains(port) else { return nil }
        return port
    }

    static func write(_ port: Int, home: URL) throws {
        let file = url(home: home)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try "\(port)\n".write(to: file, atomically: true, encoding: .utf8)
    }

    static func current(home: URL) -> Int {
        if let port = read(home: home) { return port }
        let fm = FileManager.default
        let installedBefore = fm.fileExists(atPath: home.appendingPathComponent(".jucee/models.ini").path)
            || fm.fileExists(atPath: home.appendingPathComponent(".ds4/models.ini").path)
        let port = installedBefore ? LaunchContract.legacyPort : LaunchContract.defaultPort
        try? write(port, home: home)
        return port
    }
}
