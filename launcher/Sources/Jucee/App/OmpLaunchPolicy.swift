import Foundation

enum OmpLaunchPolicy {
    private static let runningSuffix = " (running)"
    private static let blendRunningSuffix = ", running)"

    static func runningModelID(fromModelsData data: Data?) -> String? {
        guard let data,
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let rows = object["data"] as? [[String: Any]] else {
            return nil
        }
        for row in rows {
            guard let rawID = row["id"] as? String else { continue }
            let listed = rawID.trimmingCharacters(in: .whitespacesAndNewlines)
            if let running = row["running"] as? Bool {
                if running, !listed.isEmpty {
                    return listed
                }
                continue
            }
            if listed.hasSuffix(runningSuffix) {
                let unmarked = String(listed.dropLast(runningSuffix.count))
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                if !unmarked.isEmpty {
                    return unmarked
                }
            } else if listed.hasSuffix(blendRunningSuffix) {
                let stem = String(listed.dropLast(blendRunningSuffix.count))
                if let open = stem.lastIndex(of: "("),
                   !stem[..<open].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                   !stem[stem.index(after: open)...].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    return stem + ")"
                }
            }
        }
        return nil
    }

    static func sessionArguments(fromModelsData data: Data?) -> [String] {
        guard let modelID = runningModelID(fromModelsData: data) else { return [] }
        return ["--model", "jucee/\(modelID)"]
    }
}
