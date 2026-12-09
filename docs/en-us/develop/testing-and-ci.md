# Testing, CI & Release

MaaPetit separates fast source/unit verification (run on every push and pull request) from Windows x64 binary packaging and release publishing (triggered manually via `workflow_dispatch` on `main`).

## Local Verification Commands

### 1. Manifest, Lockfile & Syntax Gate

Run from the repository root with Python `3.11+`:

```powershell
python scripts/release.py check
```

`verify_source()` validates all of the following in a couple of seconds:

- `requirements.txt` and `requirements.lock` (including `--hash=sha256:...` digests) match every wheel in `build/runtime.lock.json`.
- `client/package.json`, `client/src-tauri/tauri.conf.json`, and `client/src-tauri/Cargo.toml` share the exact same client version string.
- Every OCR file in `build/resource-models.lock.json` (`det.onnx`, `rec.onnx`, `keys.txt`) matches its pinned byte size and SHA-256 hash.
- Every fragment in `interface.json` `import` and every locale dictionary in `interface.json` `languages` exists on disk.
- Every tracked `.json` file (excluding JSONC `tsconfig*.json`) parses cleanly, every `.py` file passes `compile()`, and no tracked source file reaches GitHub's `100 MiB` limit.

### 2. Python Unit Test Suite (`unittest`)

Install `numpy`, `opencv-python` (or `opencv-python-headless`), and `scipy`, or use an assembled `.build/runtime-*/python/python.exe`, then run the standard-library test runner:

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

Key test modules under `tests/`:

- `test_docs_and_mcp.py`: checks `docs/nav.json` schema, 1:1 `docs/zh-cn/` and `docs/en-us/` file parity, all relative Markdown links/images and GitHub-slug `#anchor` targets, UTF-8 without BOM, absence of raw HTML block tags in `docs/{zh-cn,en-us}/**`, and `ai/mcp_server.py` `read_manual` multi-file and single-file fallback paths.
- `test_i18n_integrity.py`: checks translation key parity across `interface.json`, `tasks/*.json`, `options/*.json`, and `resource/i18n/*.json`.
- `test_coastal_ai.py`, `test_fishing_and_gold.py`, `test_fishing_hardening.py`, `test_fishing_pr_nav_enhancements.py`, `test_fishing_stats.py`: tests `ort_ctypes` v2 session safety, golden-rim targeting, `M`-map coastal return, smooth 180-degree turns, and radiant catch dialogue parsing.
- `test_cooking_vision.py`, `test_safe_eat_precheck.py`, `test_eat_and_popups.py`, `test_pickup_filter.py`, `test_resident_assist.py`, `test_rhythm_vision.py`, `test_rhythm_audio.py`, `test_rhythm_audio_capture.py`: tests purple/gold ingredient protection, unobstructed `Z` food precheck, pickup filters, Resident Assist vision logic, audio templates/HPSS/chart assembly, and loopback format conversion plus streaming resampling.
- `test_display_profiles.py`, `test_hdr_controller_compat.py`, `test_config_and_window.py`, `test_daily_clock.py`, `test_release_cache.py`, `test_telemetry.py`: tests `16:9` / `16:10` viewport normalization, `custom+hwnd` HDR compatibility, release client cache validation, and telemetry redaction.

### 3. Frontend & Rust Client Checks

```powershell
# TypeScript typecheck + Vite production bundle (client/dist)
Push-Location client
pnpm install --frozen-lockfile
pnpm run build
Pop-Location

# Rust compile check & unit tests (including cross-platform src/hdr/ math tests)
Push-Location client/src-tauri
cargo check --locked
cargo test --locked
Pop-Location
```

## GitHub Actions Workflows (`.github/workflows/`)

| Workflow File | Trigger | Runner(s) | Purpose |
| --- | --- | --- | --- |
| `ci.yml` | `push` & `pull_request` on `main` | `windows-2022`, `ubuntu-24.04` | Runs `python scripts/release.py check` + `unittest` (`python-checks`) and `pnpm install --frozen-lockfile` + `pnpm run build` (`client-checks`) |
| `build-windows.yml` | `workflow_dispatch` on `main` | `ubuntu-24.04`, `windows-2022` | Finalizes `CHANGELOG.md` & versions (`prepare`), builds Windows x64 packages (`build`), creates tag/delta patches/GitHub Release (`publish`), and calls mirror sync (`mirrors`) |
| `sync-update-mirrors.yml` | `workflow_call` or `workflow_dispatch` | `ubuntu-24.04` | Uploads full zip, `.patch.zip` files, checksums, and `releases.json` to SourceForge when `sourceforge_project` is configured |
| `mirrorchyan_release.yml` | `workflow_dispatch` (triggered by `publish`) | `ubuntu-latest` | Uploads `MaaPetit-v*-win-x86_64.zip` to MirrorChyan (`rid: MaaPetit`) on `architect9331/MaaPetit` |
| `mirrorchyan_release_note.yml` | `workflow_dispatch` (triggered by `publish`) | `ubuntu-latest` | Syncs release notes for the published tag to MirrorChyan |

## Release Automation & `CHANGELOG.md`

Ordinary commits and pull requests only sync source code and run `ci.yml`; they never build release installers. During day-to-day development, record user-facing changes under `## [待发布]` at the top of `CHANGELOG.md`.

When ready to cut a release on `main`, trigger `Build Windows x64`:

```powershell
gh workflow run build-windows.yml --ref main
# Optional: specify patch, minor, major, or an explicit version such as 0.10.0
gh workflow run build-windows.yml --ref main -f version=minor
```

### How `scripts/publish_release.py` Manages Versions

1. **No-op guard**: If `CHANGELOG.md` has no entries under `## [待发布]` and the top versioned heading is already published on GitHub Releases, `prepare` sets `should_build=false` and skips compilation.
2. **Automatic version bump**: When `## [待发布]` has entries, `prepare` increments the patch version in `interface.json` (for example `0.9.5` -> `0.9.6`), bumps the three client version files (`client/package.json`, `client/src-tauri/Cargo.toml`, `client/src-tauri/tauri.conf.json`) if `client/` changed since the previous release, replaces `## [待发布]` with `## [<version>] - YYYY-MM-DD`, and commits and pushes to `main`.
3. **Retry merging**: If a previous run finalized a version heading on `main` but failed during compilation or upload, the next run merges any new `## [待发布]` bullets by category into that unpublished version heading instead of creating duplicate version numbers.
4. **Major/minor releases**: Either rename the top `CHANGELOG.md` heading to `## [0.10.0]` beforehand or pass `-f version=minor` / `-f version=0.10.0` to `workflow_dispatch`.
5. **Tagging & integrity verification**: After `build` succeeds on `windows-2022`, `publish` creates tag `v{version}` pointing to the exact prepared commit SHA, rewrites relative `docs/...` links in release notes to GitHub blob URLs, uploads all archives and SHA-256 manifests, verifies remote asset hashes on GitHub, marks the release as pre-release, and triggers MirrorChyan and update-mirror sync.
6. **Failure safety**: If `publish` fails midway, the incomplete GitHub Release stays in **draft** state. You can re-run the failed `publish` job on the same workflow run to resume uploading from the identical commit. If an existing tag or draft belongs to a different commit SHA, `publish` halts rather than moving tags or mixing artifacts across commits.

## Incremental Delta Updates (`scripts/incremental.py`)

During `publish`, `scripts/incremental.py` hashes every individual file inside `MaaPetit-v{version}-win-x86_64.zip` and emits:

- `MaaPetit-v{version}-update.json`: per-file SHA-256 manifest retaining file inventories for the **10 most recent baseline versions** (bootstrapped from the previous version's full runtime zip on first adoption, then chained forward from the prior manifest).
- `MaaPetit-v{target}-from-v{base}.patch.zip`: direct delta archive from each retained baseline version to `{target}`. If a delta archive is greater than or equal to the full runtime zip in size, only the full zip is published.
- `MaaPetit-v{version}-SHA256SUMS.txt`: covers the full runtime zip, source zip, `update.json` manifest, and every `.patch.zip` file.

On the user's machine, the desktop updater matches its local `interface.json` version against available `.patch.zip` entries, verifies local baseline file hashes, changed files, and deletion lists before applying, backs up replaced paths for atomic rollback on error, preserves `config/` and user account state, and writes the new project version last. If baseline verification fails or no direct patch applies, the updater automatically downloads the full runtime zip. Legacy clients continue downloading the full Windows zip until upgraded once.

## Update Mirrors & Dynamic Speed Switching

Mirror configuration lives in `build/update-mirrors.json` (embedded into the Rust client at compile time and read by release scripts):

```json
{
  "repository": "architect9331/MaaPetit",
  "github_proxies": [],
  "sourceforge_project": null
}
```

### Client Download Racing & Failover Rules

- **Pre-download probe**: For update packages larger than `1 MiB` with a published SHA-256 digest, the client races GitHub and configured GH-Proxy nodes concurrently before starting the full download, reading at most `512 KiB` per mirror with a `6-second` timeout. A GH-Proxy node wins if it measures **at least 20% faster** than GitHub. GitHub requests honor the user's system/configured network proxy; mirror nodes connect directly. (GitHub PAT tokens, if configured, are sent **only** to the GitHub API.)
- **Mid-download re-evaluation**: Every `15 seconds` during download, the client checks transfer throughput. It switches mirrors mid-flight only if the candidate mirror measured **at least 50% faster** and, after accounting for re-downloading already transferred bytes, is projected to save **at least 25% of remaining time**.
- **Unmeasured & stalled fallbacks**: Unmeasured fallback mirrors trigger a switch if throughput stays below `8 KiB/s` continuously for `30 seconds` while total progress is under `25%`. Connection timeouts, `20 seconds` with zero data, file-size mismatches, or final SHA-256 mismatches also trigger immediate failover to the next mirror.
- **SourceForge final fallback**: SourceForge never participates in pre-download speed races; it serves as the last-resort binary fallback, while version metadata queries try configured endpoints sequentially.

### Configuring SourceForge Mirror Sync

When `build/update-mirrors.json` sets `"sourceforge_project"` to a non-null project slug, `sync-update-mirrors.yml` runs `scripts/sync_update_mirrors.py sourceforge` over SSH to mirror the full runtime zip, delta `.patch.zip` files, and checksums, writing root `releases.json` only after every binary asset upload succeeds (source archives and per-file `update.json` manifests stay on GitHub):

1. Create the SourceForge project, register an upload SSH public key, and configure repository variable `SOURCEFORGE_USERNAME` plus secrets `SOURCEFORGE_SSH_KEY` and `SOURCEFORGE_KNOWN_HOSTS` (verified against official `frs.sourceforge.net` host key fingerprints).
2. Before shipping a client with `"sourceforge_project"` enabled, seed the current release manually with `python scripts/sync_update_mirrors.py sourceforge --tag v{version}` and verify public `releases.json` and asset downloads.
3. If mirror upload fails after a GitHub Release succeeds, re-run `Sync update mirrors` independently without rebuilding binaries. Older historical folders on SourceForge can be pruned as needed while keeping the current version directory and root `releases.json`.
