import Foundation

struct AccountMemory: Equatable, Codable {
    var seen: String?
    var left: String?
}

enum AccountStep: Equatable {
    case hand(String)
    case stayOut
    case save(String)
    case bootstrap
    case nothing
}

enum AccountDecision {
    static func proven(peers: [[String: Any]], account: String?, node own: String?,
                       proof: (String, String) -> String) -> Bool {
        guard let account, let own, !own.isEmpty else { return false }
        return peers.contains { peer in
            guard (peer["self"] as? Bool) != true, (peer["offline"] as? Bool) != true,
                  let probe = peer["probe"] as? [String: Any],
                  let answer = probe["supervisor"] as? [String: Any],
                  let node = answer["nodeId"] as? String, !node.isEmpty, node != own,
                  let shown = (answer["account"] as? [String: Any])?["proof"] as? String
            else { return false }
            return shown == proof(account, node)
        }
    }

    static func recheck(proven: Bool, provenBefore: Bool, due: Bool) -> Bool {
        proven != provenBefore || (proven && due)
    }

    static func decide(mine: String?, held: String?, provenPeer: Bool = false,
                       memory: inout AccountMemory,
                       fingerprint: (String) -> String) -> AccountStep {
        if let mine, let left = memory.left, fingerprint(mine) == left { memory.left = nil }
        guard let held else {
            if let mine { return .save(mine) }
            if provenPeer && memory.left == nil { return .bootstrap }
            return .nothing
        }
        let print = fingerprint(held)
        if let mine {
            if mine == held {
                memory.seen = print
                memory.left = nil
                return .hand(held)
            }
            if memory.left == print || memory.seen == print {
                memory.seen = nil
                memory.left = print
                return .save(mine)
            }
            return .hand(held)
        }
        if memory.seen == print {
            memory.seen = nil
            memory.left = print
            return .stayOut
        }
        if memory.left == print { return .stayOut }
        return .hand(held)
    }

    static func confirmed(cluster: String?, handed: String, memory: inout AccountMemory,
                          fingerprint: (String) -> String) {
        guard cluster == "same" else { return }
        memory.seen = fingerprint(handed)
        memory.left = nil
    }
}
