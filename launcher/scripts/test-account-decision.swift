import Foundation

@main
struct AccountDecisionCheck {
    static func main() {
        var failed = 0
        func require(_ ok: Bool, _ what: String) {
            print(ok ? "  ok    \(what)" : "  FAIL  \(what)")
            if !ok { failed += 1 }
        }
        let mark = { (key: String) in "fp:" + key }
        func decide(mine: String?, held: String?, provenPeer: Bool = false,
                    _ memory: AccountMemory) -> (AccountStep, AccountMemory) {
            var after = memory
            let step = AccountDecision.decide(mine: mine, held: held, provenPeer: provenPeer,
                                              memory: &after, fingerprint: mark)
            return (step, after)
        }
        let seal = { (account: String, node: String) in "p:" + account + "@" + node }
        func peer(node: String, proof: String?, offline: Bool = false, isSelf: Bool = false) -> [String: Any] {
            var account: [String: Any] = ["status": "available", "cluster": "none"]
            if let proof { account["proof"] = proof }
            return ["self": isSelf, "offline": offline, "nodeId": node,
                    "probe": isSelf ? NSNull() : ["answered": true, "supervisor": ["nodeId": node, "account": account]]]
        }
        func proven(_ peers: [[String: Any]], account: String?, node: String? = "n1") -> Bool {
            AccountDecision.proven(peers: peers, account: account, node: node, proof: seal)
        }
        func confirm(_ cluster: String?, handed: String, _ memory: AccountMemory) -> AccountMemory {
            var after = memory
            AccountDecision.confirmed(cluster: cluster, handed: handed, memory: &after, fingerprint: mark)
            return after
        }
        let none = AccountMemory(seen: nil, left: nil)

        let (fresh, freshMemory) = decide(mine: nil, held: "K", none)
        require(fresh == .hand("K") && freshMemory == none,
                "a new Mac is handed the account's key and counts it as its own only once the supervisor holds it, "
                    + "so a hand-over that failed is tried again")

        require(confirm("same", handed: "K", none) == AccountMemory(seen: "fp:K", left: nil)
                && confirm("other", handed: "K", none) == none && confirm(nil, handed: "K", none) == none,
                "the key counts as this Mac's when the supervisor answers same, and on no other answer")

        let (steady, steadyMemory) = decide(mine: "K", held: "K", AccountMemory(seen: "fp:K", left: nil))
        require(steady == .hand("K") && steadyMemory == AccountMemory(seen: "fp:K", left: nil),
                "a Mac that holds the account's key, seen before, changes nothing")

        let (removed, removedMemory) = decide(mine: nil, held: "K", AccountMemory(seen: "fp:K", left: nil))
        let (stillOut, _) = decide(mine: nil, held: "K", removedMemory)
        require(removed == .stayOut && removedMemory == AccountMemory(seen: nil, left: "fp:K") && stillOut == .stayOut,
                "a Mac whose key was removed here leaves it, and is never given it back")

        let (readded, readdedMemory) = decide(mine: "K", held: "K", AccountMemory(seen: nil, left: "fp:K"))
        require(readded == .hand("K") && readdedMemory == AccountMemory(seen: "fp:K", left: nil),
                "a Mac added again to the account's cluster holds it as its own again")

        let (other, otherMemory) = decide(mine: "J", held: "K", none)
        require(other == .hand("K") && otherMemory == none,
                "a Mac in another cluster keeps its key and saves nothing over the account's")

        let (stayed, stayedMemory) = decide(mine: "K", held: "J", AccountMemory(seen: "fp:K", left: nil))
        require(stayed == .hand("J") && stayedMemory == AccountMemory(seen: "fp:K", left: nil),
                "a Mac still on the old key when the account moved on overwrites nothing")

        let (restarted, restartedMemory) = decide(mine: "J", held: "K", AccountMemory(seen: nil, left: "fp:K"))
        require(restarted == .save("J") && restartedMemory == AccountMemory(seen: nil, left: "fp:K")
                && confirm("same", handed: "J", restartedMemory) == AccountMemory(seen: "fp:J", left: nil),
                "a Mac that left the account's key and holds a new one saves its own in its place")

        let (swapped, swappedMemory) = decide(mine: "J", held: "K", AccountMemory(seen: "fp:K", left: nil))
        require(swapped == .save("J") && swappedMemory == AccountMemory(seen: nil, left: "fp:K"),
                "and so does one whose key changed between two reads")

        let (first, _) = decide(mine: "K", held: nil, none)
        require(first == .save("K"), "the first Mac with a key saves it to an account that holds none")

        let solo = [peer(node: "n1", proof: "p:A@n1", isSelf: true)]
        let (empty, emptyMemory) = decide(mine: nil, held: nil, provenPeer: proven(solo, account: "A"), none)
        require(empty == .nothing && emptyMemory == none,
                "a solo Mac with no key and an account with none makes nothing, its own proof counting for nothing")

        let sameAccount = solo + [peer(node: "n2", proof: "p:A@n2")]
        let (boot, bootMemory) = decide(mine: nil, held: nil, provenPeer: proven(sameAccount, account: "A"), none)
        require(boot == .bootstrap && bootMemory == none,
                "a Mac with no key makes one when a Mac on the network proves it is on the same Apple Account")

        let otherAccount = solo + [peer(node: "n2", proof: "p:B@n2")]
        let (stranger, strangerMemory) = decide(mine: nil, held: nil,
                                                provenPeer: proven(otherAccount, account: "A"), none)
        require(stranger == .nothing && strangerMemory == none,
                "a Mac on another Apple Account is no reason to make a key, so the two can still join by the code")

        let unproven = solo + [peer(node: "n2", proof: nil),
                               ["self": false, "offline": false, "nodeId": "n3", "probe": NSNull()],
                               ["self": false, "offline": false, "nodeId": "n4",
                                "probe": ["answered": true, "supervisor": ["nodeId": "n4"]]]]
        require(!proven(unproven, account: "A"),
                "a Mac that proves no account, an older build or one signed out of iCloud, proves nothing")

        require(!proven(sameAccount, account: nil),
                "a Mac that could not read its own account counts no Mac as on it")

        require(!proven(solo + [peer(node: "n2", proof: "p:A@n2", offline: true)], account: "A")
                && !proven([peer(node: "n1", proof: "p:A@n1", isSelf: true)], account: "A"),
                "an offline Mac and this Mac itself are not a second Mac on the account")

        require(!proven(solo + [peer(node: "n3", proof: "p:A@n2")], account: "A"),
                "a proof copied from one Mac and shown under another Mac's id proves nothing")

        require(!proven(solo + [peer(node: "n1", proof: "p:A@n1")], account: "A"),
                "a Mac's own proof shown back to it under its own id, by another machine, proves nothing")

        require(!proven(sameAccount, account: "A", node: nil) && !proven(sameAccount, account: "A", node: ""),
                "a Mac that does not know its own id counts no Mac as on its account")

        let firstOfPair = [peer(node: "n1", proof: "p:A@n1", isSelf: true), peer(node: "n2", proof: "p:A@n2")]
        let secondOfPair = [peer(node: "n2", proof: "p:A@n2", isSelf: true), peer(node: "n1", proof: "p:A@n1")]
        let (raceOne, _) = decide(mine: nil, held: nil, provenPeer: proven(firstOfPair, account: "A", node: "n1"), none)
        let (raceTwo, _) = decide(mine: nil, held: nil, provenPeer: proven(secondOfPair, account: "A", node: "n2"), none)
        let (lost, lostMemory) = decide(mine: nil, held: "W", provenPeer: true, none)
        let (settled, settledMemory) = decide(mine: "W", held: "W", provenPeer: true,
                                              confirm("same", handed: "W", lostMemory))
        require(raceOne == .bootstrap && raceTwo == .bootstrap && lost == .hand("W") && lostMemory == none
                && settled == .hand("W") && settledMemory == AccountMemory(seen: "fp:W", left: nil),
                "two Macs on one account that meet both make a key, and the one CloudKit refused is handed the "
                    + "winner's and keeps it, never making a second")

        require(AccountDecision.recheck(proven: true, provenBefore: false, due: false),
                "a Mac with no key reads the account again as soon as a Mac on it appears")
        require(AccountDecision.recheck(proven: false, provenBefore: true, due: false),
                "and as soon as that Mac stops showing its proof, as it does once it made the key and answers "
                    + "only its cluster, so the second Mac takes the key in seconds, not at the five-minute read")
        require(AccountDecision.recheck(proven: true, provenBefore: true, due: true)
                && !AccountDecision.recheck(proven: true, provenBefore: true, due: false),
                "while a Mac on the account stays, it reads again only when the retry is due")
        require(!AccountDecision.recheck(proven: false, provenBefore: false, due: true),
                "and with no Mac on the account in sight it waits for the five-minute read")

        let (leftNoBoot, leftNoBootMemory) = decide(mine: nil, held: nil,
                                                    provenPeer: proven(sameAccount, account: "A"),
                                                    AccountMemory(seen: nil, left: "fp:K"))
        require(leftNoBoot == .nothing && leftNoBootMemory == AccountMemory(seen: nil, left: "fp:K"),
                "a Mac that left a cluster makes no new key, even beside a Mac on its own account")

        let (leftStayOut, _) = decide(mine: nil, held: "K", provenPeer: true,
                                      AccountMemory(seen: "fp:K", left: nil))
        require(leftStayOut == .stayOut,
                "a Mac that removed its key stays out even beside a Mac on its own account")

        let (newKey, _) = decide(mine: nil, held: "J", AccountMemory(seen: nil, left: "fp:K"))
        require(newKey == .hand("J"), "a Mac that left one key takes a new key the account holds, like any Mac")

        let (back, backMemory) = decide(mine: "K", held: nil, AccountMemory(seen: nil, left: "fp:K"))
        require(back == .save("K") && backMemory.left == nil,
                "holding the key it left again clears the mark")

        let suite = "jucee-account-memory-check"
        let scratch = FileManager.default.temporaryDirectory.appendingPathComponent(suite + "-\(getpid())")
        try? FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let shared = UserDefaults(suiteName: suite)!
        func store(_ name: String, under parent: URL? = nil) -> (AccountMemoryStore, UserDefaults) {
            shared.removePersistentDomain(forName: suite)
            let folder = parent ?? scratch.appendingPathComponent(name)
            return (AccountMemoryStore(file: folder.appendingPathComponent("account.json"), defaults: shared), shared)
        }
        func oldKeys(_ defaults: UserDefaults) -> AccountMemory {
            AccountMemory(seen: defaults.string(forKey: AccountMemoryStore.seenKey),
                          left: defaults.string(forKey: AccountMemoryStore.leftKey))
        }

        let (leftStore, leftDefaults) = store("left")
        leftDefaults.set("fp:K", forKey: AccountMemoryStore.leftKey)
        leftStore.migrate()
        let leftLoaded = leftStore.load()
        let (leftStep, _) = decide(mine: nil, held: "K", leftLoaded)
        let leftMode = (try? FileManager.default.attributesOfItem(atPath: leftStore.file.path))?[.posixPermissions]
            as? NSNumber
        require(leftLoaded == AccountMemory(seen: nil, left: "fp:K") && leftStep == .stayOut
                && oldKeys(leftDefaults) == none && leftMode?.intValue == 0o600,
                "a Mac that left its account's cluster before the memory moved to account.json still stays out after "
                    + "the update, the memory moved into a file only this user reads")

        try? FileManager.default.removeItem(at: leftStore.file.deletingLastPathComponent())
        leftStore.migrate()
        require(leftStore.load() == none,
                "once moved, deleting ~/.jucee forgets the memory, since the old keys are gone with it")

        let (movedStore, movedDefaults) = store("moved")
        movedDefaults.set("fp:K", forKey: AccountMemoryStore.leftKey)
        movedStore.migrate()
        let (movedStep, _) = decide(mine: "J", held: "K", movedStore.load())
        require(movedStep == .save("J"),
                "and one that left it for a key of its own keeps saving its own, not handed the one it left")

        let (seenStore, seenDefaults) = store("seen")
        seenDefaults.set("fp:K", forKey: AccountMemoryStore.seenKey)
        seenStore.migrate()
        let (seenStep, _) = decide(mine: nil, held: "K", seenStore.load())
        require(seenStep == .stayOut && oldKeys(seenDefaults) == none,
                "a Mac whose key is removed after the update still leaves the account's key it held before it")

        let (newerStore, newerDefaults) = store("newer")
        newerStore.save(AccountMemory(seen: "fp:J", left: nil))
        newerDefaults.set("fp:K", forKey: AccountMemoryStore.leftKey)
        newerStore.migrate()
        require(newerStore.load() == AccountMemory(seen: "fp:J", left: nil) && oldKeys(newerDefaults) == none,
                "memory a newer build already wrote to account.json wins over the old keys, which are dropped")

        let blocker = scratch.appendingPathComponent("blocker")
        FileManager.default.createFile(atPath: blocker.path, contents: Data())
        let (blockedStore, blockedDefaults) = store("blocked", under: blocker)
        blockedDefaults.set("fp:K", forKey: AccountMemoryStore.leftKey)
        blockedStore.migrate()
        require(oldKeys(blockedDefaults) == AccountMemory(seen: nil, left: "fp:K"),
                "when account.json cannot be written, the old keys stay, so the next start moves them")

        let (emptyStore, _) = store("empty")
        emptyStore.migrate()
        require(!FileManager.default.fileExists(atPath: emptyStore.file.path) && emptyStore.load() == none,
                "a Mac with no old memory writes nothing")

        shared.removePersistentDomain(forName: suite)
        try? FileManager.default.removeItem(at: scratch)

        print(failed == 0 ? "account decision: ok" : "account decision: \(failed) failed")
        exit(failed == 0 ? 0 : 1)
    }
}
