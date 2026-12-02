# Security

What this software trusts, and what it does not. Read this before pointing a
Jucee machine at a network you did not set up yourself.

## The short version

A Mac in **no cluster** trusts its network, as Jucee always has: anything that
can reach its supervisor's port can read what the machine reports and act on it.
That is the trade for a single Mac at home.

A Mac in a **cluster** -- one the setup wizard added, or one whose `cluster.key`
sits beside its registry ([`docs/CLUSTER.md`](docs/CLUSTER.md)) -- answers another
machine only with a proof: a signature from another member of the cluster, or the
cluster's API key. A browser logs in with the API key, and an API client sends it as a
bearer token. By default the API key is made from the cluster key; you can set your own
in Engine settings. Pressing `Remove` on that row takes every Mac out of the cluster
and back to trusting its network (it is refused while any Mac of the cluster is not
answering).
The builds it installs and the links between its engines are held to the same key.
Its own window and scripts reach it over loopback and are never asked.

Everything is plain HTTP on the LAN. On a network that is not yours (a café, a
shared building, the internet), run Jucee in a cluster or not at all, and see
"What the key does not do" below.

## What a machine on the network can do

The supervisor listens on one port (the machine's, in `~/.jucee/port`: 47291 for a new install; the app
passes `--host 0.0.0.0`, so it answers on every interface). The engines listen on
loopback, and the supervisor is their only door.

**To a Mac in no cluster**, a machine or process on the same network can start and
stop models with any registry entry and settings (control writes need
`--allow-control`, which the app always passes); read the machine's report (its
hardware, memory, the last lines of its log with model names and paths); read any
`.gguf` in the models directory (`/models/file?name=`); write the registry, which is
what the engine is started with; and ask the machine to pull a build (`/app/pull`).

**To a Mac in a cluster**, none of that without a proof: a write with no signature,
no API key and no login's cookie is refused with an error message, and so is a read or
a chat request with neither the API key nor a login's cookie. A signature covers the method, the path with its query string,
the SHA-256 of the body, a time within a minute and a nonce used once, so a captured
request cannot be changed or sent again. The console's own files and `/health` answer
anyone, so a browser can show the login.

From the network, in either case, nothing reads files outside the models directory,
writes outside it and the registry, or runs a shell: every engine argument arrives
as a separate `argv` word.

## The app update

A Mac running the Jucee app compares its build with every machine it sees and, when
one is newer, stages that machine's app; once nothing is loaded, the app quits and a
LaunchAgent installs the staged build, keeps the old one, and puts it back if the new
one does not answer ([`docs/APP_BUNDLE.md`](docs/APP_BUNDLE.md)). In a cluster a
build is staged only when it carries the cluster key's signature over its SHA-256,
so a machine outside the cluster cannot hand one of its members code to run.
A Mac in no cluster stages any newer build it sees. It checks that the whole file
arrived and that the bundle's code signature is intact, neither of which says who
made it:
on a network with a hostile machine, keep it out of reach or put it in a cluster.

## Adding a Mac

The setup wizard answers only this machine's own window (loopback). It shows the
other Mac's SSH host key before anything is typed, pins the one shown in
`~/.jucee/known_hosts` and checks it strictly after, and refuses an add that names
another. The login's password is typed once: ssh takes it through an askpass that
asks this supervisor over loopback with a one-time token, the Thunderbolt setup
takes it on `sudo -S`'s input, and the cluster key goes there on ssh's input -- so
neither the password nor the key is on any command line or in any log, and the
password lives in memory for that add only ([`docs/CLUSTER.md`](docs/CLUSTER.md)).

A Mac with Jucee open and no Remote Login joins by a code instead: the two machines
agree a secret by ECDH, the adder having committed to its key before it saw the
other's; both windows show the same six digits; and only after the person presses
`Add` does the key cross, once, sealed to that secret. A machine in the middle makes
the two screens show different digits; one that guesses has one chance in a million.
A Mac in a cluster answers no join.

A Mac signed in to the same Apple Account can take the cluster key from the
account's private iCloud database, where the app keeps it in an encrypted field,
in a build signed with the iCloud entitlement. Only that account reads its
private database; a Mac that already holds another key keeps it. The app hands
the key to the supervisor over loopback only, with a token only this user can
read, and neither writes it to a log
([`docs/CLUSTER.md`](docs/CLUSTER.md), *Your Apple Account*).

When the account holds no key, a Mac makes one only when a Mac on the network
proves it is on the same account: each Mac shows an HMAC of its own node id,
keyed with the account's user record name in Jucee's iCloud container, and the
app counts a Mac only when that proof is the one its own record name makes for
that node id, and never counts one shown under its own node id. The record name
is not shown or logged. To anyone without it the
proof says nothing the node id it is bound to does not already say: it does not
name the account, and two Macs' proofs cannot be told to share one. A Mac on
another account is no reason to make a key, so it can still be joined by the
code. A Mac that records another Mac's proof and shows it under that node id
can make a Mac on that same account make the key the two would have made on
meeting; it cannot make a Mac on another account make one, and a key made goes
only to that account's private database.

A release built from a tag is signed with the project's Developer ID and notarized
(`.github/workflows/release.yml`); a build from source is signed ad hoc, and a Mac
that downloads one asks for Privacy & Security's "Open Anyway" once.

## Between the engines

A run across machines gives every engine a token, the cluster key's HMAC over the
run's id. The token itself is never sent over the network; each link of the run (the tensor world's control
and mesh links, the side link, a pipeline's hello) proves both ends hold it before
anything else crosses it. Machines in no cluster give no token, and their links
check that a rank runs the same model, build and settings, not who sent it.

## What the key does not do

- **It does not encrypt.** The console and the API are plain HTTP, so the API key a
  browser types or a client sends, and everything a request carries, can be read off
  the network. Reading the API key gives the reader the console and the API of the
  cluster; it is not the cluster key, which never crosses the network, so the reader
  cannot sign as a machine, install a build or join a run.
- **It does not guard a Mac in no cluster**, which is open as described above.
- **The models directory** is the one folder the network can read files from, by base
  name and `.gguf` suffix, and in a cluster only with a proof.
- **A page another origin serves** can read a supervisor's answers only when it is on
  this machine's own network (the `Origin` check, and no `*`), and writes need the
  JSON content type a page cannot send without asking first.

## Reporting a vulnerability

Report a security problem privately, not in a public issue: use **Report a
vulnerability** on this repository's **Security** tab, which reaches the
maintainers alone. Say what someone could do with it and from where (this
machine, another machine on the network, a browser), the build you found it on
(Engine settings, About, in the console, or the release you installed), and the
steps that show it. Please give a fix time to ship before publishing anything
about it.
