# Cluster setup and the cluster key

Jucee secures a group of Macs with one shared secret, the cluster key. You set up every Mac from the one you
installed Jucee on: a setup wizard finds your other Macs, installs Jucee on them, and gives each one the key.
Requests whose Host header names another machine are also refused. This document is the authority on the subject;
supervisor/README.md says what the server does with the key.

## Threat model before the cluster key
- Any LAN host can serve an ad-hoc-sealed bundle with a newer version, and every peer that pulls it installs it.
- Any LAN host can write a registry entry (extraArgs `--trace ~/.zshrc`), launch it and send a prompt: code
  execution with no bundle at all.
- The engine's transport hello carries no secret: the first host to dial a coordinator with a well-formed hello
  takes a rank.

## The key, and what it guards
- 256 random bits, `~/.jucee/cluster.key`, mode 0600, made by the wizard. It never crosses the network in clear:
  the supervisors talk plain HTTP, so a key sent as a header would be read by anyone listening.
- **Requests are signed, not keyed.** Every request from another machine carries `X-Jucee-Signature: v1 <time>
  <nonce> <hmac>`, the HMAC-SHA256 over the method, the path with its query string, the time, the nonce and the
  body's SHA-256. The server refuses one more than
  60 s from its clock or with a nonce it has seen in that window (a replay). CommonCrypto's CCHmac with
  kCCHmacAlgSHA256 (libSystem; CommonDigest is already used for SHA-256) computes it, and the MAC is compared with
  timingsafe_bcmp(), never memcmp. The key's 32 bytes come from arc4random_buf(3).
- Guarded, on a machine in a cluster: every write, read and chat request from another machine (registry writes,
  launch and stop, pulls and the app update, engine settings, the download token, the bench's writes) by a
  signature, the cluster's API key, or a login cookie (below); only `/cluster/apikey/epoch` and `/cluster/leave`
  take a signature alone. A machine
  in no cluster guards nothing, as before.
  A chat request relayed to the machine that owns the model (`?machine=`, relay_peer) is signed like every other
  request one supervisor sends another.
- **The console.** The app's own window reaches its machine over loopback and is trusted there. A browser on
  another machine logs in with the cluster's API key (below). The chrome acts on this machine and the strip
  acts on a run through this machine's server (docs/CONSOLE.md), so a page only ever writes to the machine that served
  it.
- **Peers prove membership.** A machine counts as a peer by advertising `_ds4._tcp` and answering
  `/supervisor`, which anyone on the network can do, so on a machine in a cluster that is not enough: every signed
  GET it answers carries `X-Jucee-Proof: v1 <hmac>`, the HMAC under the key of "jucee proof v1", the request's nonce
  and the SHA-256 of the body it sends back. The poll checks it, and a peer is a member only when its last
  `/supervisor` answer was proven. Only members are synced from (`/registry/sync`, `/registry/here`), relayed to,
  planned onto and taken builds from; `/peers` says `member` for each row, and the console offers a login link only
  to a member. The app's own window logs in to another Mac's console by itself only when the page asking is that
  Mac's console: plain HTTP, the host and port the window shows, and a row of `/peers` that is a member, answering,
  not this Mac and on that port; a reply that arrives after the window has moved to another page is dropped. A peer that answers without proof is listed, and the log says so once. A machine in no cluster calls
  every peer a member, as before.
- **Builds.** A pulled build is written to `Jucee.app.zip.part` and renamed into place only after its hash and the
  cluster's signature check out, so a transfer that fails leaves nothing that `/app/bundle` would hand on. The staged
  manifest carries the archive's SHA-256 and an HMAC of it; the installer refuses a build
  whose HMAC is not the cluster's. A machine with no key keeps today's rule until it joins.
- **The engine.** Each rank is given a per-run token, HMAC(key, run id), in its environment (DS4_TP_TOKEN); the
  hello is a challenge and answer over it (each side's nonce, each side's HMAC), so the token never crosses the
  wire and a host without the key cannot take a rank.

## The API key: a browser or a client on another machine
A machine in a cluster answers another machine's request (reads, writes, and chat alike) only with
one of three proofs, the way oMLX's console takes its server's API key:
- **Another machine's signature** (`X-Jucee-Signature`): every request a machine sends another one is
  signed, its reads too, so the cluster's own traffic needs nothing typed.
- **The cluster's API key as a bearer** (`Authorization: Bearer <key>`): an API client's, an agent's.
- **A browser's login cookie.** A browser on another machine gets the console's own files and a login page; the
  login takes the API key once and gives a session cookie (`HttpOnly`, `SameSite=Strict`), 24 hours, or 30 days
  when the browser is remembered. The links from one machine's console to another's carry a login good for a
  minute, so moving between the machines of a cluster asks nothing.
A machine's own window and scripts reach it over loopback and are never asked; a machine in no cluster answers
everyone, as before. The API key is the cluster key's HMAC over a label, so every machine of the cluster has the
same one without storing it -- until the operator sets their own (below) -- and Engine settings' `API key` row
shows it in a machine's own window, to copy -- in
the form a person types on a phone: its first 80 bits in Crockford's base 32, four groups of four
(`k7m2-x9pd-hw3r-4qvt`), taken in any case, with or without the dashes, an o for a zero and an i or l for a one.
80 bits is past guessing over a network; the 64 hex characters it was are still taken where they were written
down. **The operator's own key** (Engine settings, Network, `API key`, as oMLX takes its server's key)
replaces the made one exactly as typed -- 8 to 128 characters, no spaces -- for a login and a bearer
alike. It is kept in `api.key` beside the cluster key (0600) on every Mac, and it reaches the others sealed: a pad
and a MAC from the cluster key and a fresh nonce, the key's version under the MAC, so only a Mac holding the
cluster key can read it and only as the version it was sent with. Setting it on a Mac in no cluster makes that Mac
a cluster of one. That Mac then secures, without asking, every other Mac it can: any Mac that runs Jucee with no
key, has Remote Login on, lets this Mac sign in with the operator's SSH key and no password, and whose host key is
already in the operator's own `~/.ssh/known_hosts`. It lists the remaining Macs so the operator can secure them
from Add machines. Both Secure and a code join hand over the operator's API key as their last step. `Remove` takes every Mac back to trusting its network: each is told, signed, to
drop its cluster key, its key version and its API key, and then this one does -- refused, naming them, while a Mac
of the cluster is not answering, since it would keep its key and refuse the rest. `New key` (the same row) makes a
random key in the short form and sets it as the operator's own. Setting a key retires the old one: the key and
every login's cookie and link are made with a version number (`cluster.epoch` beside the key), and the press
moves it on here and on every Mac of the cluster that answers, each told by a request signed with the cluster
key -- never on the API key's word, which would let a holder of a leaked key log everyone out -- and never
backwards. The old key and every login with it stop at once on every Mac; each phone, browser and client logs in
again with the new one. A Mac away at the time is sent the higher version when another next reads its
`/supervisor` (it says its `apiKeyEpoch`, a number, only to a read that passes the cluster check). The cluster key itself does not
change: the API key does not give it away, and it never crossed the network. A Mac that was stolen holds the
cluster key, and taking it out needs a new cluster key handed to the others over a fresh channel -- a separate
removal, not this. Behind the login a browser draws only the brand and the login card: it knows nothing of the machines until
the key is given, and a refused read is not a lost connection. The API key is
not the cluster key: the console is plain HTTP on the LAN, so a key a browser or a client sends can be read off
the network, and what that reader gets is the console and the API -- never the key the machines sign with.

## The wizard
The wizard has two parts. The UI is a page in the console, shown in the app's own window over loopback, which is
trusted. The work is done by the supervisor, which already browses Bonjour and tracks the peers. The page follows
docs/CONSOLE.md's rules. Every route of the wizard answers only this machine's own window: a page on another
machine cannot drive a login.
1. The list (`GET /cluster/candidates`): the Macs announcing Remote Login (`_ssh._tcp`, which macOS announces for
   every Mac that has it on, browsed beside Jucee's own `_ds4._tcp`) and whether this machine is in a cluster. Each is
   resolved in the domain the browse reported (`local.`; dns_sd.h: "as reported to the DNSServiceBrowseReply()
   callback" -- a NULL domain resolved nothing, and the list came back with every host empty), this Mac's own
   Remote Login is left out, and so is anything that is not a Mac: a NAS or a Pi announces `_ssh._tcp` too, and a
   Mac is the one that answers `<name>._device-info._tcp` with a model naming Mac (`model=Mac17,15`; a NAS or a Pi
   typically does not answer it). The page lists a Mac there to install only when no Jucee answers at its host: one that
   does is secured by the join (4), never installed over again.
2. The host key (`GET /cluster/hostkey?host=`): `ssh-keyscan -t ed25519` and `ssh-keygen -l` read the Mac's key and
   say its fingerprint, shown before any login; with it, the supervisor tries this Mac's own SSH key as this login (BatchMode, password and
   keyboard prompts off, a known_hosts of that one line) and says `keyLogin`, and `passwordNeeded` -- false only when
   the key signs in and that Mac's Thunderbolt setup passes its `--check` or `sudo -n` needs no password. The
   Thunderbolt step runs the bundle's script through `/bin/bash` with the app's own folder
   (`--install '/Library/Application Support/Jucee'`), as the app does: the copy in the bundle has no execute bit,
   so running it directly is refused. An add names the fingerprint the person saw; any other is refused, and
   the key shown is the one pinned in `~/.jucee/known_hosts` and checked strictly (`StrictHostKeyChecking=yes`) on
   every connection after.
3. The add (`POST /cluster/add {host, user, password, fingerprint}`, its steps at `GET /cluster/add`), one at a time:
   - contact: one login, over an SSH master connection that carries every step after (`ControlMaster`), so the
     password is asked once. ssh asks it through `SSH_ASKPASS`, which is this supervisor's own program run as its
     askpass: OpenSSH closes every inherited descriptor at its start, so the password cannot come by a pipe; the
     askpass asks this supervisor over loopback with the add's one-time token (`POST /cluster/askpass`), is
     answered once, and the token is refused after. The password lives in memory for that add only and is on no
     command line and in no log.
   - copy: this machine's own app archive (the one the update path serves) by scp, checked there by its SHA-256;
   - install: unpacked into `/Applications` (a login that cannot write there is told an administrator's can);
   - key: this machine's key (made on the first add, 32 bytes from arc4random_buf, 0600) written there through
     ssh's input into `~/.jucee/cluster.key` (0600), never on a command line;
   - thunderbolt: the app's own Thunderbolt setup there (`jucee-thunderbolt-setup.sh --install`: each port its own
     address, the bridge taken apart, the script copied root-owned with the service that keeps it so; docs/APP_BUNDLE.md,
     *Thunderbolt for RDMA*), run as root by `sudo -S` with the login's password on sudo's input -- ssh gives the
     command no terminal, and sudo reads its input then (measured 2026-10-27) -- skipped when `--check` says it is
     done; and whether the Mac lists an RDMA device, by `ibv_devices` (Source: tn3205-ibv-devices). Neither stops
     the add: a Mac joins either way, and what is left is said beside "is in this cluster" (`thunderbolt` in the
     add's state). A login that is not an administrator's is told so in sudo's own sentence, and the app there asks
     for an administrator's password when it starts. This is why the install path is the DMG alone, no installer
     package: the setup that needs root comes over the same login.
   - start: `open -a Jucee` in that Mac's logged-in session, then its `/supervisor` heard saying
     `clusterKeyed: true` (which every supervisor now reports, never the key itself).
   A Mac with Jucee already is keyed and left to the update path for its build. A Mac in another cluster (a key
   that is not this one's) is said to be so and left as it is.
4. The join -- a Mac with Jucee open and no Remote Login: Remote Login is optional, and a Mac
   without it, which someone installed Jucee on by hand, joins with a code instead. Remote Login wins: a Mac running Jucee with Remote Login on is secured by the add above, its password
   over SSH, which skips the copy and the install where Jucee answers (`/cluster/add` says its `steps`) -- a headless
   Mac has no screen to read a code off. The join is for a Mac running Jucee in no cluster (its `/supervisor` says
   `clusterKeyed: false`) with no Remote Login, which someone opened Jucee on by hand. Choosing one starts the join
   (`POST /cluster/invite`, this machine's own window):
   the two supervisors agree a secret by ECDH on P-256 -- Security's SecKeyCopyKeyExchangeResult (Source:
   apple-seckey-key-exchange), keys made by SecKeyCreateRandomKey and in no keychain (Source: apple-seckey-random),
   public keys as X9.63 `04||X||Y` (Source: apple-seckey-x963), a point off the curve refused at import (measured
   2026-10-27). The adder commits to its public key (`POST /cluster/join {from, commit}`, its SHA-256) before it is
   given the joiner's, and reveals it after (`/cluster/join/reveal`), so a machine in the middle has to choose its own
   keys before it can compute either side's code: its one chance is to guess six digits. Both windows then show the
   same six digits, the SHA-256 of both public keys and the secret -- the joiner's own window opens a dialog by itself, with who asks,
   the code and `Refuse` (`GET /cluster/join`, `/cluster/join/refuse`, loopback). The person checks the codes match
   and presses `Add` here (`POST /cluster/invite/confirm`): the key crosses once (`/cluster/join/key`), XORed with an
   HMAC of the secret and authenticated by another over both public keys, and the joiner writes it (0600) only if the
   seal matches. `GET /cluster/join` answers `state` (`idle`, `asked`, `joined`, `refused`) and the adder's name, so
   the joiner's window says which cluster this Mac is in from that state, never from a sentence. A Mac in a cluster
   answers no join; one join at a time on each side, five minutes at most; a refused step ends it. Nothing is
   installed by the join: that Mac has Jucee already (downloaded, or copied).
5. Sending Jucee to such a Mac: in the app's own window the wizard offers `Send Jucee by AirDrop`, which opens the
   system's AirDrop sharing window on this app's archive (`Resources/app/Jucee.app.zip`, the one the update path
   serves; NSSharingService, "In most cases this will display a sharing window", Source:
   apple-nssharingservice-perform) and the person picks the Mac. Between Macs on one Apple Account it is accepted and
   saved there with no prompt ("sign in to the same Apple Account to automatically accept and save the items",
   Source: apple-airdrop-same-account); the person opens Jucee there once, and it is listed in the wizard to join
   (4). No setting, no key typed. That one open is the floor: macOS lets no app put software on a Mac where nothing
   is listening. The page asks the window by a WebKit message handler, which answers only the main frame of a page
   this machine serves itself (`frameInfo`, Source: apple-wkscriptmessage-frameinfo) -- the window also shows other
   machines' consoles -- and does that one thing; a browser is not offered it. A Mac opens an app that arrived this
   way without Privacy & Security's "Open Anyway" only once the build is notarized (below).
6. "Add machines" works from any machine of the cluster, in its own window, with the key it holds. Not built: a new
   cluster key for every member (a stolen Mac holds the current one); Remove and a fresh Secure stand in for it.
7. RDMA over Thunderbolt is enabled once on each Mac, then a restart. On macOS 26 that is in macOS Recovery ("first
   enable it in macOS Recovery": `rdma_ctl enable` in its Terminal, Source: tn3205-enable-in-recovery). On macOS 27
   it is a switch, System Settings > Privacy & Security > Developer Tools > RDMA over Thunderbolt: no Apple page
   found says so, and on a MacBook Pro on macOS 27.0.1 it was switched on there with no Recovery and `rdma_ctl
   status` then printed "enabled" (measured 2026-11-05). Neither is anything an app can do, and RDMA needs macOS 26.2
   and Thunderbolt 5 (Source: tn3205-macos-26-2-tb5). Every machine says whether its own is on: `/supervisor`'s
   `rdma`, `rdma_ctl status`'s word ("enabled" where it was switched on, measured 2026-10-27; it needs no privilege)
   and how many devices `ibv_devices` lists (Source: tn3205-ibv-devices), read once at start since it changes only
   across a restart. The console shows it on each machine's card ("on", or the word and where it is switched on),
   names the Macs it is off on when a run goes over TCP, and the wizard says it for each Mac it adds or joins.
   What `rdma_ctl status` prints on a Mac where it is off has not been checked; anything but "enabled" is shown
   as that word. Everything after it needs no screen -- but Jucee is a menu-bar app and runs only
   in a logged-in session, so a Mac with no screen needs automatic login (System Settings > Users & Groups) to come
   back after a restart; the wizard's last step says so when nobody is logged in there.

## Your Apple Account
A Mac signed in to the same Apple Account as the others joins their cluster when Jucee runs on it, with no login,
code or Remote Login. The app (`AppleAccountTrust`) keeps the cluster key in the account's private iCloud database:
one record, `JuceeCluster` named `jucee-cluster`, the key in an encrypted field, in the container
`iCloud.com.jucee.launcher`. Only that account can read its private database, which is what makes the record the
trust. Every five minutes, and when the server starts, the app reads the record and hands the supervisor what it
found over loopback (`POST /cluster/account`, own window only, with the token the supervisor writes at start to
`~/.jucee/app.token`, 0600, so another user or a sandboxed app cannot hand it a key):
- the account holds a key and this Mac holds none: the supervisor writes it as its cluster key, as a join does, and
  this Mac is in the cluster;
- the account holds a key and this Mac holds the same: nothing changes;
- the account holds another key: this Mac keeps its own, and the wizard says it is in another cluster;
- the account holds none and this Mac holds one: the app saves it there, so the next Mac on the account joins.
A solo Mac with no key and an account with none makes no key, so a single Mac stays in no cluster on a home network.
Nor does a Mac on another Apple Account: a Mac with no key, whose account holds none, makes one only when a Mac on the
local network proves it is on the same account, and has not left a cluster itself. Each Mac's app asks iCloud for
the account's user record name in the container, which CloudKit gives a user the first time they use the container
("CloudKit assigns them a unique identifier", Apple's `CKContainer`). The design relies on that name being the same on
every Mac of the account; if it were not, Macs on one account would make no key on their own and would join by SSH or
the 6-digit code instead. The app hands its supervisor an HMAC-SHA256 of the
Mac's own node id keyed with that name; `/supervisor` shows it as `account.proof`, and every Mac's `/peers` carries it in the Mac's probe. The app counts
a Mac answering on the network as on its account only when the proof it shows is the one its own record name makes for
that Mac's node id. A Mac on another account, one signed out of iCloud and an older build show no proof that matches,
so nothing is made, and the two join with the code or over SSH as any two Macs do. Two Macs on the same account that
meet both make a key in that account's private database; CloudKit takes the first save of the record and refuses the
other with `serverRecordChanged`, and the Mac refused takes the key that won, so both hold the same key with
no code or SSH. That holds only inside one account: each account's private database is its own ("the private database
is different for each unique user", Apple's `CKRecord.ID`), which is why the proof comes first. A Mac that made the
key answers only its cluster from then on, so the other stops seeing its proof; the app reads the account again when a
Mac that proved it is on the account stops showing it, and takes the key then rather than at the next five-minute read. A key is taken only
while iCloud says the account is there, and counts as this Mac's once the supervisor answers that it holds it. When a Mac that held the account's key loses it -- its key removed here -- the app
remembers that it left that key and never takes it back from the account; the record stays, for the Macs still in
the cluster. It remembers in `~/.jucee/account.json` (0600), so deleting `~/.jucee` forgets; an app updated from a
build that remembered in its preferences moves them there on its first start and deletes them, so the update does not
take back a Mac that left. A new key the account holds later it takes like any Mac on the account. A Mac that held the account's
key, or left it, and now holds a new one of its own saves its own in its place, whether or not a read came in
between: removing a key unlocks every Mac and refuses while one is away, so a key a Mac left is no Mac's (a first
add that failed leaves one the same way). The rules are one function
(`AccountDecision`), apart from iCloud. The app reads iCloud only when it is signed with the iCloud entitlement, which a
Developer ID signature with a provisioning profile grants (`make app SIGN_ID=... TEAM_ID=... PROVISION_PROFILE=...`,
launcher/README.md); every other build leaves iCloud alone and the account says nothing. A Mac signed out of iCloud
is said to be, and joins with the code or over SSH. Discovery stays on the local network: the account carries the
key, never the list of Macs. A Developer ID build uses the container's Production environment, where a record type
is not made by its first save: `JuceeCluster` with its encrypted `key` field is deployed from the CloudKit dashboard
before the first release that carries this, or every save is refused.

## Developer ID and notarization
Gatekeeper refuses a quarantined app that is not signed with a Developer ID and notarized ("macOS Catalina and later
also require software to be notarised", Apple's "Safely open apps on your Mac", 102445); an ad-hoc bundle needs
Privacy & Security > Open Anyway. So a download, and the AirDrop path above, need Developer ID + notarization (the
Apple Developer Program); files copied over SSH carry no quarantine. A release built from a tag is signed and notarized by `.github/workflows/release.yml` with the
Developer ID credentials kept as the repository's secrets (docs/APP_BUNDLE.md).

## SSH host-key verification and askpass
- The SSH host key fingerprint is shown on first contact before any login and pinned in `~/.jucee/known_hosts`.
- The askpass helper asks the supervisor over loopback with a one-time token; the password is never written to disk.
