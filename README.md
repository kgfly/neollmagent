# NeoLLMAgent

**The context engine of a terminal-first AI coding agent, in Rust.** It builds
context from your repository instead of guessing at it: before an answer is
composed, it knows where every symbol is defined, what refers to what, and which
code chunks are semantically closest to the question. That knowledge lives in
two on-disk caches — both on by default, both incremental, neither needing a
network connection or a model server.

The project refers to some other open-source agent projects for design
inspiration, but everything here is a native Rust implementation: symbol
ranking, repository-map rendering, code-aware chunking and embedding retrieval
in one binary, with no runtime dependencies beyond SQLite and LanceDB, both
compiled in.

| | Symbol cache | Semantic cache |
| --- | --- | --- |
| **Answers** | where is `X` defined? who refers to it? what does the rank-ordered repository map look like? | which functions and classes are *about* this question? |
| **Built from** | tree-sitter tags for 20 languages | code-aware chunks (`neo-semantic`) |
| **Updated** | per changed file, on every command and in `neo index watch` | re-embedding only text it has never seen |
| **Stored in** | `.neollmagent/index/tags.v1.db` (SQLite) | `.neollmagent/index/semantic.v1.db` (SQLite) + `semantic.lance/` (LanceDB vectors) |

Symbols are exact, cheap, and updated per file, so the cache can stay hot after
every keystroke. Embeddings are fuzzy and expensive, so the semantic cache keeps
a content-keyed embedding cache: renaming a file, dropping a tag, or rebuilding
the index never pays for an embedding twice. Run both and one filesystem watcher
feeds each of them; turn either off in `config.toml` or with a CLI flag and every
command still works.

## What you get

```console
$ neo index rebuild                     # scan the project into both caches
$ neo index status                      # counts, sizes, freshness
$ neo map                               # ranked repository map, fitted to a token budget
$ neo map --query "ranking"             # focus the map on a question
$ neo symbols search config             # fuzzy lookup over the symbol index
$ neo symbols refs load_config          # every reference site
$ neo symbols outline src/lib.rs        # definitions in one file
$ neo symbols search Point --kind struct
$ neo query "how are chunks embedded"   # semantic retrieval
$ neo index watch                       # keep both caches fresh while you edit
$ neo config show                       # effective configuration, layer by layer
```

Everything is scoped to a project root (`neo -C path/to/project …`, defaulting to
the current directory). The first scan parses every supported file; later scans
reuse the cache and only touch what changed. Index keys use `/` separators on
every platform, so a cache built on one OS is readable on another.

Both caches build concurrently on a shared directory snapshot when it pays off,
and sequentially otherwise; `[index] build = "auto" | "parallel" | "sequential"`
controls it.

## Languages

Bash, C, C++, C#, CSS, Go, HTML, Java, JavaScript, JSON, Kotlin, Markdown, PHP,
Python, Ruby, Rust, Swift, TOML, TypeScript and YAML get full symbol extraction.
A `lang-all` build adds the long tail (Dart, Elixir, Elm, Fortran, Haskell, HCL,
and more). Files in any other language are still chunked for the semantic cache,
so retrieval works even where the symbol index has nothing to say.

## Configuration

Configuration is layered, highest precedence first:

1. CLI flags (`--map-tokens`, `--no-semantic-cache`, …)
2. `NEO_<SECTION>__<KEY>` environment variables, e.g. `NEO_SEMANTIC__ENABLED=false`
3. `.neollmagent/config.toml` in the project — **only when trusted** (`--trust-project`)
4. `$XDG_CONFIG_HOME/neo/config.toml` (usually `~/.config/neo/config.toml`)
5. `/etc/neo/managed.toml` (or `$NEO_MANAGED_CONFIG`)
6. Built-in defaults

`neo config init` writes a commented project file; `neo config path` shows where
each layer lives. Both caches are on out of the box, and a project file is
ignored until you pass `--trust-project`, so cloning a repository cannot change
your settings by itself.

```toml
[repo_map]              # symbol cache
enabled = true          # index symbols into .neollmagent/index/tags.v1.db
map_tokens = 1024       # token budget for the ranked map; 0 disables the map
refresh = "auto"        # auto | always | files | manual
multiplier_no_files = 2 # larger budget when no files are in the chat
background = true       # background indexer + file watcher
max_cache_mb = 256      # soft cap on the index size
# ignore = ["vendor/**"]

[semantic]              # semantic cache
enabled = true          # index chunks into .neollmagent/index/semantic.v1.db
max_chunk_chars = 1500
min_chunk_chars = 120
overlap_lines = 3
batch_size = 64
max_cache_mb = 512
include_unknown_languages = true
rerank = true
min_score = 0.0
tokens_per_snippet = 512
# n_final = 25          # snippets returned; default derives from context length
# n_retrieve = 50       # candidates before reranking

[embeddings]
provider = "hash"       # built-in offline embedder
dim = 256

[index]
build = "auto"          # auto | parallel | sequential
```

Each cache can be switched off independently — `--no-symbol-cache`,
`--no-semantic-cache`, or the `enabled` keys — and every command tells you which
flag to flip when the cache it needs is disabled.

## Installing

Every release ships the same set of assets for each platform. `neo` is one
self-contained binary; the packages only differ in where it is installed and
which package manager tracks it.

| Platform | Download | Install |
| --- | --- | --- |
| Debian / Ubuntu | `neollmagent_*_linux_amd64.deb`<br>`neollmagent_*_linux_arm64.deb` | `sudo apt install ./neollmagent_*_linux_amd64.deb` |
| Fedora / RHEL | `…_linux_amd64.rpm`, `…_linux_arm64.rpm` | `sudo dnf install ./neollmagent_*_linux_amd64.rpm` |
| Arch Linux | `…_linux_amd64.pkg.tar.zst`, `…_linux_arm64.pkg.tar.zst` | `sudo pacman -U neollmagent_*_linux_amd64.pkg.tar.zst` |
| Linux (any) | `…_linux_amd64.tar.gz`, `…_linux_arm64.tar.gz` | `tar xzf neollmagent_*_linux_amd64.tar.gz` then `sudo install -m755 neollmagent_*_linux_amd64/neo /usr/local/bin/` |
| macOS | `…_darwin_arm64.dmg`, `…_darwin_amd64.dmg` | open the image, double-click *Install neo.command* |
| macOS (archive) | `…_darwin_arm64.tar.gz`, `…_darwin_amd64.tar.gz` | `tar xzf neollmagent_*_darwin_arm64.tar.gz` then `sudo install -m755 neollmagent_*_darwin_arm64/neo /usr/local/bin/` |
| Windows | `neollmagent_*_windows_amd64-setup.exe` | run the installer; it adds `neo.exe` to `PATH` |
| Windows (portable) | `neollmagent_*_windows_amd64.zip` | unzip `neo.exe` anywhere on `PATH` |

`SHA256SUMS.txt` covers every asset in the release:

```sh
sha256sum -c SHA256SUMS.txt --ignore-missing
```

Then confirm the binary works and build your first cache:

```console
$ neo --version
$ cd path/to/a/project
$ neo index rebuild
$ neo index status
```

### First launch: unsigned builds

Releases are **not code-signed**, where signing requires a paid Apple developer
account and a paid Windows certificate. All installation packages are built
exclusively by the GitHub CI/CD pipeline.

- **macOS** — right-click the downloaded image or binary and choose *Open* the
  first time, or clear the quarantine flag before using it:
  ```sh
  xattr -c neollmagent_*_darwin_arm64.dmg
  ```
- **Windows** — on the SmartScreen prompt, click *More info* → *Run anyway*.

Every release does carry
[GitHub build provenance](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations),
so you can cryptographically confirm a download really was built by this
repo's CI:

```sh
gh attestation verify <downloaded-file> -R kgfly/neollmagent
```

## Workspace layout

| Crate | Contents |
| --- | --- |
| `neo-repomap` | tagger, language registry, ranking, mapper, tree-context renderer, persistent symbol index, indexer, symbol tools |
| `neo-semantic` | chunker, hash embedder, chunk/vector index, LanceDB store, retrieval |
| `neo-config` | typed settings, layered loading, env overlay, profiles, unknown-key warnings |
| `neo-cli` | the `neo` binary |

## Documentation

- [`docs/developer.md`](docs/developer.md) — building from source, tests, coverage,
  cross-platform checks, release tooling.
- [`docs/ci-cd.md`](docs/ci-cd.md) — workflows, release assets, branch protection.

## Platforms

| What | Linux | macOS | Windows |
| --- | --- | --- | --- |
| Prebuilt binary | x64 / arm64 | arm64 / x64 | x64 |
| Config dir | `$XDG_CONFIG_HOME/neo` | `$XDG_CONFIG_HOME/neo` | `%APPDATA%\neo` |
| Data dir | `$XDG_DATA_HOME/neo` | `$XDG_DATA_HOME/neo` | `%LOCALAPPDATA%\neo` |
| Managed config | `/etc/neo/managed.toml` | `/etc/neo/managed.toml` | `%PROGRAMDATA%\neo\managed.toml` |

`NEO_CONFIG_DIR`, `NEO_DATA_DIR` and `NEO_MANAGED_CONFIG` override those paths on
every platform.

The caches are plain files — SQLite plus a LanceDB directory — so no
platform-specific service, runtime, or model server is required.
