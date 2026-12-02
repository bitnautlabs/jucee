import Foundation

struct AccountMemoryStore {
    static let seenKey = "AppleAccountClusterKeySeen"
    static let leftKey = "AppleAccountClusterKeyLeft"

    let file: URL
    let defaults: UserDefaults

    func load() -> AccountMemory {
        guard let data = try? Data(contentsOf: file),
              let decoded = try? JSONDecoder().decode(AccountMemory.self, from: data) else {
            return AccountMemory(seen: nil, left: nil)
        }
        return decoded
    }

    func save(_ memory: AccountMemory) {
        if memory.seen == nil && memory.left == nil {
            try? FileManager.default.removeItem(at: file)
            return
        }
        try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        if let data = try? JSONEncoder().encode(memory) {
            try? data.write(to: file, options: .atomic)
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
        }
    }

    func migrate() {
        let old = AccountMemory(seen: defaults.string(forKey: Self.seenKey), left: defaults.string(forKey: Self.leftKey))
        guard old.seen != nil || old.left != nil else { return }
        if !FileManager.default.fileExists(atPath: file.path) { save(old) }
        guard FileManager.default.fileExists(atPath: file.path) else { return }
        defaults.removeObject(forKey: Self.seenKey)
        defaults.removeObject(forKey: Self.leftKey)
    }
}
