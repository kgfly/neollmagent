# CI/CD setup

How the workflows in `.github/workflows/` are wired, what they need from the
repository, and how to reproduce or trigger them. The build/test instructions
themselves are in [`developer.md`](developer.md).

## 1. The pieces

| File | Kind | Purpose |
| --- | --- | --- |
| `pr.yml` | gate | fmt + clippy + tests on 3 OSes, debug build + smoke test, coverage floor on Linux |
| `checks.yml` | gate | `lang-all` grammars, MSRV 1.90, `cargo deny` |
| `build-matrix.yml` | reusable | native builds for 5 OS/arch targets, one archive each |
| `package.yml` | reusable | `.deb`/`.rpm` (nfpm), Arch `.pkg.tar.zst`, Windows `-setup.exe` (Inno Setup), macOS `.dmg` |
| `nightly.yml` | scheduled | dated `nightly-YYYYMMDD` pre-releases when `main` moved |
| `release.yml` | tag | archives + packages + `SHA256SUMS.txt` + provenance attestations + GitHub Release |
| `issue-reopen.yml` | event | lets a reporter reopen their own closed issue with `/reopen` |

`pr.yml` and `checks.yml` are the *required* checks; the other five never gate a
merge.

## 2. Secrets and permissions

No custom secrets are needed. Everything uses the automatic `GITHUB_TOKEN`:

- `pr.yml`, `checks.yml`, `build-matrix.yml`, `package.yml`, `release.yml` (meta/build): `contents: read`
- `release.yml` (publish): `contents: write`, `id-token: write`, `attestations: write`
- `nightly.yml`: `contents: write` (creates and prunes releases)
- `issue-reopen.yml`: `issues: write`

Every workflow declares `permissions:` explicitly, so it keeps working if the
repository default is switched to read-only.

`arduino/setup-protoc` is passed `repo-token: ${{ secrets.GITHUB_TOKEN }}` only
to dodge the unauthenticated GitHub API rate limit while downloading `protoc`.

## 3. Required checks (branch protection)

Settings → Branches → add a rule for `main`:

- **Require status checks to pass before merging**, with these required:
  - `Test (ubuntu-latest)`
  - `Test (macos-latest)`
  - `Test (windows-latest)`
  - `Coverage`
  - `Optional grammars`
  - `MSRV`
  - `cargo-deny`
- require branches to be up to date before merging
- require at least one approving review (and do not allow administrators to
  bypass)
- block force pushes and deletions
- require linear history

The names above are the job `name:` values, so renaming a job means updating
the protection rule as well. `concurrency: cancel-in-progress` on `pr.yml` means
a superseded run is cancelled rather than queued, so the check list does not
grow one entry per push.

## 4. Repository settings

Settings → General:

- squash merges only (linear `main`), auto-delete head branches, allow auto-merge
- Actions: read-only default `GITHUB_TOKEN` permissions, "Require approval for
  first-time contributors", do not allow workflows from forks to access secrets

Settings → Code security:

- Dependabot alerts (and security updates) **on** — `.github/dependabot.yml`
  already asks for weekly `cargo` and `github-actions` updates, grouped so that
  the tree-sitter grammars and the LanceDB/Arrow/DataFusion stack each arrive as
  one PR instead of twenty
- secret scanning + push protection **on**
- CodeQL is optional; `cargo deny` already covers licenses and RustSec
  advisories (`deny.toml` is the policy file)

## 5. Creating a release

```console
$ git switch main && git pull
$ git tag v0.1.0
$ git push origin v0.1.0
```

`release.yml` validates the tag shape (`vX.Y.Z`), builds all targets, packages
them (`package.yml`), writes `SHA256SUMS.txt`, attests provenance, and
publishes. Verify a download with:

```console
$ gh attestation verify neollmagent_0.1.0_linux_amd64.tar.gz -R kgfly/neollmagent
```

The release carries 15 assets:

| Family | Files |
| --- | --- |
| checksums | `SHA256SUMS.txt` |
| Linux amd64 | `.tar.gz`, `.deb`, `.rpm`, `.pkg.tar.zst` |
| Linux arm64 | `.tar.gz`, `.deb`, `.rpm`, `.pkg.tar.zst` |
| Windows amd64 | `.zip`, `-setup.exe` |
| macOS arm64 | `.tar.gz`, `.dmg` |
| macOS amd64 | `.tar.gz`, `.dmg` |

Attestations are provenance only — they are not Apple notarization or Windows
Authenticode signing, so the first-launch warnings documented in the README
remain.

## 6. Nightlies

Runs daily at 09:00 UTC. The `check` job compares the newest `nightly-*` tag's
commit with `HEAD` and skips the build when they match, so a quiet week produces
no nightlies. Manual run: Actions → **Nightly** → *Run workflow* → `force: true`.
Only the 3 newest nightlies are kept; older releases *and* their tags are
deleted.

## 7. Not wired up (on purpose)

- **crates.io**: `cargo publish` needs a token and a decision about which
  crates are public API. The workspace is not published today; add a
  `publish.yml` with `CARGO_REGISTRY_TOKEN` when it is.
- **Distro and package-manager repositories** (Homebrew tap, winget manifest,
  AUR, an apt/yum repository): each needs an external repo plus credentials.
  The release already carries the `.deb`, `.rpm`, `.pkg.tar.zst` and archives
  such a job would publish.
- **macOS notarization / Windows signing**: needs an Apple Developer ID and a
  code-signing certificate. Until then every installer is unsigned and the
  README's *First launch: unsigned builds* section applies.

## 8. Coverage

`pr.yml` runs `cargo llvm-cov` on Linux and fails below `MIN_COVERAGE`
(currently set just under the measured value of the workspace). Raise it when
coverage improves; never lower it to unblock a PR. Locally:

```console
$ cargo llvm-cov --workspace --summary-only
$ cargo llvm-cov --workspace --html
```
