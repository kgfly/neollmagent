# Developer guide

How to build, run, test and release NeoLLMAgent on your own machine. Everything
below assumes you have the repository checked out and a shell in its root:

```console
$ cd /path/to/neollmagent
```

**Repository layout**

| Path | Contents |
| --- | --- |
| `crates/neo-repomap` | symbol cache: tagger, languages, ranking, mapper, tree-context, persistent index |
| `crates/neo-semantic` | semantic cache: chunker, embedder, LanceDB vector store, retrieval |
| `crates/neo-config` | layered TOML settings, env overlay, profiles |
| `crates/neo-cli` | the `neo` binary |
| `packaging/` | deb/rpm, Arch, Windows and macOS installer definitions |
| `docs/` | this guide (+ [`ci-cd.md`](ci-cd.md) for the CI/CD wiring) |
| `.github/workflows/` | PR gate, build matrix, nightly, release, issue maintenance |

## 1. Prerequisites

### All platforms

- **Rust 1.90 or newer** through [rustup](https://rustup.rs); the workspace's
  `rust-version` (in `Cargo.toml`) is the single source of truth. The LanceDB
  crates track recent compilers closely, so build with a current stable
  toolchain — that is what CI does.

  ```console
  $ rustup toolchain install stable --component rustfmt --component clippy
  $ rustup default stable
  $ rustc --version
  ```

- **`protoc`** (Protocol Buffers compiler) — required, because the vector store
  (`lance-encoding`) generates protobuf bindings in a build script. Every
  platform CI job installs it before building.

  | OS | Command |
  | --- | --- |
  | Debian/Ubuntu | `sudo apt-get install -y protobuf-compiler` |
  | Fedora/RHEL | `sudo dnf install -y protobuf-compiler` |
  | Arch | `sudo pacman -S --needed protobuf` |
  | macOS | `brew install protobuf` |
  | Windows | `choco install protoc` or `scoop install protobuf` |

  Without a package manager, download a standalone release from
  <https://github.com/protocolbuffers/protobuf/releases>, unpack it, and put
  `bin/protoc` on `PATH` (or set `PROTOC=/abs/path/to/protoc`). CI does exactly
  that with `arduino/setup-protoc`.

- **A C toolchain** (`cc`) and **pkg-config**-less SQLite: `rusqlite` is built
  with the `bundled` feature, so SQLite itself compiles from source and no
  system `libsqlite3` is required. You only need the platform linker:

  | OS | What you need |
  | --- | --- |
  | Linux | `build-essential` (or `gcc`/`clang` + `make`) |
  | macOS | Xcode command line tools: `xcode-select --install` |
  | Windows | MSVC build tools (the `stable-x86_64-pc-windows-msvc` toolchain) |

Nothing else: there is no network access at runtime, no model server to run, and
no database service to start. Both caches are plain files under
`.neollmagent/index/` in the project you point the CLI at.

## 2. Build

```console
$ cargo build                 # debug
$ cargo build --release       # optimised
$ cargo build -p neo-cli      # just the binary
```

The binary lands at `target/debug/neo` (`target\debug\neo.exe` on Windows).
There is exactly one build profile — the vector store is always LanceDB — so
`protoc` (§1) is always required and no feature flags change which storage
engine you get.

### Optional grammars

The long-tail tree-sitter grammars are a feature so a plain build stays small.
`neo-repomap` ships the common languages by default; to accept everything the
parser set supports:

```console
$ cargo build -p neo-cli --features neo-repomap/lang-all
```

### Packaging

The installers are generated from a single `neo` binary; none of them need a
Rust toolchain to *run*. `.github/workflows/package.yml` wires them into
nightlies and releases, and the same steps work locally. Each package is built
from a *staged* tree, exactly as CI does it: unpack a `build-matrix.yml` archive
so that `stage/neo` sits next to `README.md`, `LICENSE` and `docs/`, then run:

```console
$ mkdir -p dist
$ VERSION=0.1.0 ARCH=amd64 nfpm package -f packaging/nfpm.yaml -p deb -t dist/
$ VERSION=0.1.0 ARCH=amd64 nfpm package -f packaging/nfpm.yaml -p rpm -t dist/
```

The macOS image only builds on macOS, and it reads the archive itself:

```console
$ VERSION=0.1.0 ARCH=arm64 ./packaging/macos/make-dmg.sh  # reads incoming/*.tar.gz
```

On Windows, stage the archive at `stage\` and build the installer with
[Inno Setup](https://jrsoftware.org/isinfo.php); the script picks up
`stage\neo.exe`, the docs, and writes `packaging\windows\Output\`:

```console
> iscc /DMyAppVersion=0.1.0 /DMyAppArch=amd64 packaging\windows\neollmagent.iss
```

`nfpm` needs the version to start with a digit, so pre-releases use the
`0.0.0~nightly-YYYYMMDD` form while the published file names keep the real
version string. The Arch package is assembled by hand in CI (`.PKGINFO` + zstd
tarball) because `nfpm` does not emit `.pkg.tar.zst`.

## 3. Run

Run from a source checkout, either through Cargo or with the built binary:

```console
$ cargo run -p neo-cli -- index rebuild          # index the current directory
$ cargo run -p neo-cli -- -C ../other/project map # index/read another project
$ ./target/release/neo index status
```

Useful first commands:

```console
$ neo index rebuild                 # scan into both caches
$ neo index status                  # counts, backend, cache sizes, freshness
$ neo index watch                   # keep both caches warm while you edit
$ neo map                           # ranked repository map
$ neo map --query "how are chunks embedded" --map-tokens 2048 --show-repo-map
$ neo symbols search VectorStore
$ neo symbols refs chunk_source
$ neo symbols outline crates/neo-semantic/src/index.rs
$ neo query "where do we compute cosine similarity" --budget 2048
$ neo query "how is the watcher debounced" --json --limit 5
$ neo config show                   # effective settings and where they came from
$ neo config init                   # write a commented .neollmagent/config.toml
```

`neo --help` lists every subcommand, `neo <cmd> --help` its flags.

Caches are created per project root under `.neollmagent/index/`: `tags.v1.db`
for the symbol cache, and `semantic.v1.db` (chunks + embedding cache) plus
`semantic.lance/` (vectors) for the semantic cache. Deleting that directory is
always safe — it is a cache; `neo index
rebuild` recreates it, and re-embedding cost is bounded by the embedding cache
inside `semantic.v1.db`.

To start over completely:

```console
$ rm -rf .neollmagent/index && neo index rebuild
```

## 4. Test

```console
$ cargo test --workspace                       # everything
$ cargo test -p neo-semantic                   # one crate
$ cargo test -p neo-semantic embedding_cache   # tests matching a name
```

Test layout: unit tests live in each crate under `#[cfg(test)] mod tests` next
to the code they cover, and index/CLI behaviour is exercised with
`tempfile`-backed projects. Semantic-cache tests build a real LanceDB directory
(hence `tempfile`), so they need the same `protoc` as a normal build.

## 5. Lint and format

CI fails on any warning, so run these before pushing:

```console
$ cargo fmt --all --check
$ cargo clippy --workspace --all-targets -- -D warnings
```

`cargo fmt --all` fixes formatting in place.

## 6. Cross-platform checks

CI runs the gate natively on Linux (`ubuntu-latest`), macOS
(`macos-latest`, Apple silicon) and Windows (`windows-latest`, MSVC). From a
Linux box you can pre-check the Windows target without a Windows machine:

```console
$ rustup target add x86_64-pc-windows-gnu
$ sudo apt-get install -y gcc-mingw-w64-x86-64
$ cargo check --target x86_64-pc-windows-gnu --workspace --all-targets
```

Keep index keys POSIX-style (the code uses `walker::normalise_path`) so an
index produced on one OS stays readable on another.

## 7. Coverage

CI enforces a minimum line-coverage percentage over `crates/` on Linux:

```console
$ cargo install cargo-llvm-cov --locked      # once
$ rustup component add llvm-tools-preview
$ cargo llvm-cov --workspace --summary-only
$ cargo llvm-cov --workspace --html          # target/llvm-cov/html/index.html
```

The threshold lives in `.github/workflows/pr.yml` as `MIN_COVERAGE`. Measure the
current number before raising it.

## 8. Reproducing CI locally

The PR gate (`.github/workflows/pr.yml`) runs, per OS:

1. `cargo fmt --all --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test --workspace --all-targets`
4. debug build + `neo --version` / `neo --help` smoke test
5. `cargo llvm-cov` + coverage gate (Linux only)

One command that approximates it:

```console
$ cargo fmt --all --check \
  && cargo clippy --workspace --all-targets -- -D warnings \
  && cargo test --workspace --all-targets \
  && cargo build --workspace
```

`.github/workflows/checks.yml` adds the extras that only need to run once:
the long-tail grammar feature (`-p neo-repomap --features lang-all`), the MSRV
build (1.90), and `cargo deny` against `deny.toml`.

## 9. CI/CD map

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `pr.yml` | every PR, pushes to `main` | the gate in §8 on 3 OSes + coverage; requires new commits to cancel in-flight runs |
| `checks.yml` | every PR, pushes to `main` | `lang-all` grammars, MSRV 1.90, `cargo deny` (licenses/advisories) |
| `build-matrix.yml` | reusable (`workflow_call`) | native builds for linux-x64, linux-arm64, windows-x64, macos-arm64, macos-x64; one `.tar.gz`/`.zip` per target |
| `package.yml` | reusable (`workflow_call`) | turns those binaries into `.deb`, `.rpm`, `.pkg.tar.zst`, `-setup.exe` and `.dmg` packages (+ `SHA256SUMS.txt`) |
| `nightly.yml` | daily 09:00 UTC, manual | builds only if `main` moved, publishes `nightly-YYYYMMDD` pre-releases, keeps the last 3 |
| `release.yml` | tag `v*.*.*`, manual | binaries + packages, `SHA256SUMS.txt`, build-provenance attestations, GitHub Release |
| `issue-reopen.yml` | issue closed / `/reopen` comment | lets the report author reopen their own issue |

### Branch protection

`pr.yml` and `checks.yml` are designed to be *required* checks. Configure the
`main` branch (Settings → Branches → protection rule) with:

- required status checks: `Test (ubuntu-latest)`, `Test (macos-latest)`,
  `Test (windows-latest)`, `Coverage`, `Optional grammars`, `MSRV`, `cargo-deny`
- require branches to be up to date before merging
- require a pull request with at least one approval (including for
  administrators, so nobody bypasses the gate)
- block force pushes and branch deletion
- require linear history (squash or rebase merges)

Repository settings worth having on (Settings → General):

- squash merge enabled, merge commits disabled (keeps `main` linear)
- automatically delete head branches after merge
- "Allow auto-merge" on, so a green gate is enough to land a PR
- Actions → "Require approval for first-time contributors", and read-only
  `GITHUB_TOKEN` by default (every workflow here sets `permissions:` explicitly)
- Secret scanning + Dependabot alerts (Settings → Code security) on; the
  `cargo deny` job covers the license/advisory half of the same problem

Tagging a release is a two-liner once the gate is green:

```console
$ git tag v0.1.0 && git push origin v0.1.0
```

Nightlies can be triggered by hand from the Actions tab
(`Nightly` → *Run workflow* → `force: true`).

## 10. Troubleshooting

**`error: failed to run custom build command for lance-encoding` /
`Could not find protoc`** — the vector store needs `protoc` at build time.
Install it (§1) or point `PROTOC` at the binary.

**`linking with cc failed` on macOS** — install the command line tools:
`xcode-select --install`; if Xcode was just updated, run
`sudo xcodebuild -license accept`.

**`error: linker 'cc' not found` on Linux** — install `build-essential`.

**Index looks empty after changing the embedder** — vectors are keyed by the
embedder id and dimension, so `neo index status` reports a stale index and the
next scan rewrites every chunk from the embedding cache (no re-embedding). Run
`neo index rebuild` (or `neo index watch`) to repopulate immediately.

**Search returns nothing although the repo has code** — check that the cache
you need is enabled (`neo config show`); every command prints which flag to
flip (`--no-symbol-cache`, `--no-semantic-cache`, or `enabled = false`).
Also confirm the file type is covered: `neo index status` lists indexed file
counts, and unknown languages fall back to line chunking only when
`include_unknown_languages = true`.

**Project config seems ignored** — `.neollmagent/config.toml` is trusted only
with `--trust-project` (or `NEO_TRUST_PROJECT=1`), by design, so cloning a
repository cannot change your settings.

**Windows: `neo` is not recognized** — add `target\release` to `PATH`, or run
`cargo run -p neo-cli -- ...`.

**Where did the caches go?** — `<root>/.neollmagent/index/`. They are safe to
delete at any time.
