import CloudKit
import CryptoKit
import Foundation
import OSLog
import Security

final class AppleAccountTrust {
    static let shared = AppleAccountTrust()

    private static let recordType = "JuceeCluster"
    private static let recordName = "jucee-cluster"
    private static let keyField = "key"
    private static let memoryFileName = "account.json"
    private static let proofLabel = "jucee-account-proof-v1:"
    private static let every: TimeInterval = 300
    private static let keyWatchEvery: TimeInterval = 5
    private static let peerRetryEvery: TimeInterval = 15
    private static let giveUpAfter: TimeInterval = 120

    private var container: CKContainer?
    private var timer: Timer?
    private var keyTimer: Timer?
    private var lastCheckedKey: String?
    private var account: String?
    private var lastSawPeers = false
    private var lastCheckAt = Date.distantPast
    private var checking = false
    private var generation = 0

    private init() {}

    private static func entitlement(_ name: String) -> [String] {
        guard let task = SecTaskCreateFromSelf(nil),
              let value = SecTaskCopyValueForEntitlement(task, name as CFString, nil) as? [String]
        else { return [] }
        return value
    }

    static var containerIdentifier: String? {
        guard entitlement("com.apple.developer.icloud-services").contains("CloudKit") else { return nil }
        return entitlement("com.apple.developer.icloud-container-identifiers").first
    }

    func start() {
        guard let identifier = Self.containerIdentifier else { return }
        Self.store.migrate()
        container = CKContainer(identifier: identifier)
        ServerLauncher.shared.addStateListener { [weak self] in
            if ServerLauncher.shared.consoleURL != nil { self?.check() }
        }
        timer = Watch.every(Self.every) { [weak self] _ in self?.check() }
        keyTimer = Watch.every(Self.keyWatchEvery) { [weak self] _ in
            guard let self, !self.checking else { return }
            let current = Self.hex64(Self.jucee("cluster.key"))
            if current != self.lastCheckedKey {
                self.check()
                return
            }
            guard current == nil, Self.memory.left == nil, let account = self.account,
                  let port = ServerLauncher.shared.consoleURL?.port else { return }
            Self.lanPeers(port: port, account: account) { [weak self] _, proven in
                DispatchQueue.main.async {
                    guard let self, !self.checking else { return }
                    let due = Date().timeIntervalSince(self.lastCheckAt) >= Self.peerRetryEvery
                    let again = AccountDecision.recheck(proven: proven, provenBefore: self.lastSawPeers, due: due)
                    self.lastSawPeers = proven
                    if again { self.check() }
                }
            }
        }
        os_log(.info, "account: the cluster key is kept in %{public}@", identifier)
    }

    private static func jucee(_ name: String) -> URL {
        ServerLauncher.homeDirectory.appendingPathComponent(".jucee").appendingPathComponent(name)
    }

    private static func hex64(_ file: URL) -> String? {
        guard let text = try? String(contentsOf: file, encoding: .utf8) else { return nil }
        let value = String(text.prefix(64))
        guard value.count == 64, value.allSatisfy({ $0.isHexDigit }) else { return nil }
        return value.lowercased()
    }

    private static func randomHex64() -> String? {
        var bytes = [UInt8](repeating: 0, count: 32)
        guard SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes) == errSecSuccess else { return nil }
        return bytes.map { String(format: "%02x", $0) }.joined()
    }

    private static func proof(account: String, node: String) -> String {
        let code = HMAC<SHA256>.authenticationCode(for: Data((proofLabel + node).utf8),
                                                   using: SymmetricKey(data: Data(account.utf8)))
        return code.map { String(format: "%02x", $0) }.joined()
    }

    private static func lanPeers(port: Int, account: String?, completion: @escaping (String?, Bool) -> Void) {
        guard let account, let url = URL(string: "http://127.0.0.1:\(port)/peers") else {
            completion(nil, false)
            return
        }
        URLSession.shared.dataTask(with: url) { data, response, _ in
            guard let http = response as? HTTPURLResponse, http.statusCode == 200,
                  let data,
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let peers = obj["peers"] as? [[String: Any]] else {
                completion(nil, false)
                return
            }
            let node = obj["thisNode"] as? String ?? ""
            completion(node.isEmpty ? nil : Self.proof(account: account, node: node),
                       AccountDecision.proven(peers: peers, account: account, node: node,
                                              proof: Self.proof(account:node:)))
        }.resume()
    }

    private static func fingerprint(_ key: String) -> String {
        SHA256.hash(data: Data(key.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    private static var store: AccountMemoryStore {
        AccountMemoryStore(file: jucee(memoryFileName), defaults: .standard)
    }

    private static var memory: AccountMemory {
        get { store.load() }
        set { store.save(newValue) }
    }

    private func finish(_ round: Int) {
        DispatchQueue.main.async {
            if self.generation == round { self.checking = false }
        }
    }

    private func check() {
        guard let container, !checking, let port = ServerLauncher.shared.consoleURL?.port else { return }
        lastCheckedKey = Self.hex64(Self.jucee("cluster.key"))
        lastCheckAt = Date()
        checking = true
        generation += 1
        let round = generation
        DispatchQueue.main.asyncAfter(deadline: .now() + Self.giveUpAfter) { [weak self] in
            guard let self, self.generation == round, self.checking else { return }
            os_log(.error, "account: iCloud gave no answer in %d s", Int(Self.giveUpAfter))
            self.checking = false
        }
        container.accountStatus { [weak self] status, _ in
            guard let self else { return }
            guard status == .available else {
                DispatchQueue.main.async { if self.generation == round { self.account = nil } }
                self.report(port: port, status: status == .noAccount ? "noAccount"
                            : status == .restricted ? "restricted" : "unavailable", key: nil, proof: nil, round: round)
                return
            }
            container.fetchUserRecordID { [weak self] recordID, idError in
                guard let self else { return }
                if let idError {
                    os_log(.error, "account: iCloud gave no user record, so no Mac here can prove it is on this account: %{public}@",
                           "\(idError)")
                }
                let account = recordID?.recordName
                Self.lanPeers(port: port, account: account) { [weak self] proof, proven in
                    guard let self else { return }
                    DispatchQueue.main.async {
                        guard self.generation == round else { return }
                        self.account = account
                        self.lastSawPeers = proven
                    }
                    let database = container.privateCloudDatabase
                    let id = CKRecord.ID(recordName: Self.recordName)
                    database.fetch(withRecordID: id) { record, error in
                        if let error, (error as? CKError)?.code != .unknownItem {
                            os_log(.error, "account: iCloud did not answer: %{public}@", "\(error)")
                            self.report(port: port, status: "unavailable", key: nil, proof: proof, round: round)
                            return
                        }
                        let held = record?.encryptedValues[Self.keyField] as? String
                        let mine = Self.hex64(Self.jucee("cluster.key"))
                        DispatchQueue.main.async {
                            guard self.generation == round else { return }
                            self.lastCheckedKey = mine
                            var memory = Self.memory
                            let step = AccountDecision.decide(mine: mine, held: held, provenPeer: proven,
                                                              memory: &memory, fingerprint: Self.fingerprint)
                            Self.memory = memory
                            switch step {
                            case .hand(let key):
                                self.report(port: port, status: "available", key: key, proof: proof, round: round)
                            case .stayOut:
                                os_log(.info, "account: this Mac left the cluster its Apple Account holds; it is not taken back")
                                self.report(port: port, status: "available", key: nil, proof: proof, round: round)
                            case .nothing:
                                self.report(port: port, status: "available", key: nil, proof: proof, round: round)
                            case .bootstrap:
                                os_log(.info, "account: a Mac on this network proves it is on this Apple Account, which holds no key; making one")
                                guard let generated = Self.randomHex64() else {
                                    self.report(port: port, status: "available", key: nil, proof: proof, round: round)
                                    return
                                }
                                let target = CKRecord(recordType: Self.recordType, recordID: id)
                                target.encryptedValues[Self.keyField] = generated
                                database.save(target) { _, saveError in
                                    if let ckErr = saveError as? CKError, ckErr.code == .serverRecordChanged {
                                        if let winner = ckErr.serverRecord?.encryptedValues[Self.keyField] as? String {
                                            os_log(.info, "account: another Mac created the iCloud cluster key first; joining it")
                                            self.report(port: port, status: "available", key: winner, proof: proof, round: round)
                                            return
                                        }
                                        database.fetch(withRecordID: id) { existing, _ in
                                            let winner = existing?.encryptedValues[Self.keyField] as? String
                                            self.report(port: port, status: "available", key: winner, proof: proof, round: round)
                                        }
                                        return
                                    }
                                    if let saveError {
                                        os_log(.error, "account: the cluster key could not be created in iCloud: %{public}@",
                                               "\(saveError)")
                                        self.report(port: port, status: "unavailable", key: nil, proof: proof, round: round)
                                        return
                                    }
                                    os_log(.info, "account: created a cluster key in iCloud for Macs on this Apple Account")
                                    self.report(port: port, status: "available", key: generated, proof: proof, round: round)
                                }
                            case .save(let key):
                                let target = record ?? CKRecord(recordType: Self.recordType, recordID: id)
                                target.encryptedValues[Self.keyField] = key
                                database.save(target) { _, saveError in
                                    if let saveError {
                                        os_log(.error, "account: the cluster key could not be kept in iCloud: %{public}@",
                                               "\(saveError)")
                                        self.report(port: port, status: "unavailable", key: nil, proof: proof, round: round)
                                        return
                                    }
                                    os_log(.info, "account: iCloud now holds this Mac's cluster key")
                                    self.report(port: port, status: "available", key: key, proof: proof, round: round)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func report(port: Int, status: String, key: String?, proof: String?, round: Int) {
        var body: [String: String] = ["status": status]
        if let key { body["key"] = key }
        if let proof { body["proof"] = proof }
        guard let url = URL(string: "http://127.0.0.1:\(port)/cluster/account"),
              let token = Self.hex64(Self.jucee("app.token")),
              let data = try? JSONSerialization.data(withJSONObject: body) else {
            os_log(.error, "account: the server's app token is not there to report with")
            finish(round)
            return
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(token, forHTTPHeaderField: "X-Jucee-App")
        request.httpBody = data
        URLSession.shared.dataTask(with: request) { [weak self] reply, response, error in
            defer { self?.finish(round) }
            if let error {
                os_log(.error, "account: the server did not take the account's state: %{public}@", "\(error)")
                return
            }
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                os_log(.error, "account: the server refused the account's state")
                return
            }
            guard let key, let reply,
                  let answer = try? JSONSerialization.jsonObject(with: reply) as? [String: Any] else { return }
            let cluster = answer["cluster"] as? String
            DispatchQueue.main.async {
                guard let self, self.generation == round else { return }
                var memory = Self.memory
                AccountDecision.confirmed(cluster: cluster, handed: key, memory: &memory, fingerprint: Self.fingerprint)
                Self.memory = memory
            }
        }.resume()
    }
}
