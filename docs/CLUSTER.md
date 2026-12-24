# Cluster Setup & Security Model

Trust boundaries, authentication, and multi-Mac onboarding (`supervisor/{cluster.c,access.c,setup.c}`, `engine/ds4_link_auth.h`, `launcher/Sources/Jucee/Server/AppleAccountTrust.swift`). Verified by `tests/supervisor_c_test.sh`, `tests/console_ui_test.js`, and `launcher/scripts/test-account-decision.swift`.

## Threat Model

Without a cluster key on a shared LAN, any host on the network could trigger rogue bundle updates, pass arbitrary `extraArgs` (remote code execution), or hijack an unauthenticated tensor-parallel rank. Once a cluster key exists, cluster-signed writes and engine link tokens close those paths while keeping an unkeyed open-LAN mode available for single-Mac / trusted-home setups.

## Two Distinct Keys

- **Cluster key (`cluster.key`):** Never transmitted over plain HTTP. Peer-to-peer writes, bundle propagation, and engine inter-rank HELLO tokens are authenticated with HMAC signatures + timestamp replay windows (`X-Jucee-Proof`). Never logged; request bodies carrying keys are wiped after reading.
- **Cluster API key (`Authorization: Bearer` / `HttpOnly; SameSite=Strict` cookie):** Separate from the cluster key so browser/client credentials carried over plain LAN HTTP can never forge peer-signed cluster mutations (`/cluster/apikey/epoch`, `/cluster/leave`, or bundle installs). Epoch increments are monotonic (backwards epochs refused). A stolen Mac requires explicit re-keying by the operator.
- **Origin & Host guards:** Non-loopback writes require valid signatures; browser `Origin` is echoed only for LAN origins (never `*`) to block DNS-rebinding and cross-site plain-POST attacks.

## Onboarding Paths

- **Setup wizard:** Supports automated DMG + SSH install (using `known_hosts` verification and askpass, preferred over `.pkg` for clean bundle replacement) or manual 6-digit ECDH P-256 join code (5-minute expiry, off-curve keys rejected). AirDrop sharing requires one initial user open to clear macOS quarantine. macOS 26 vs 27 RDMA setup steps follow OS capabilities automatically.
- **Adding a Mac never creates a cluster key:** an unkeyed cluster stays unkeyed after an add or join. If this cluster already has a key, the new Mac is given that key; a Mac that belongs to another keyed cluster is refused and left alone. Keys are established only by the explicit Apple Account or API-key actions.
- **WKWebView bridge:** Privileged `WKScriptMessage` handlers (`juceeThunderbolt`, `juceeAirDrop`, auto-login) must accept messages only from `frameInfo.isMainFrame` on the app's own loopback console origin and cancel stale navigation handoffs.
- **Apple Account (iCloud CloudKit `JuceeCluster`):** Auto-trusts Macs signed into the same Apple Account once `account.proof` is verified. A solo Mac creates no cluster key on its own; a Mac that explicitly left a cluster stays out until rejoined. Release builds require the `JuceeCluster` CloudKit schema deployed to Production alongside Developer ID + notarization.
