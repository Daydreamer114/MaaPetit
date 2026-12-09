# Developer Overview

MaaPetit is a Windows x64 desktop assistant for Petit Planet built on Tauri 2 (Rust + React 19), MaaFramework 5.14.2, and an embedded Python 3.12.10 Agent. Every external dependency, native DLL, Python wheel, and OCR model is pinned by version and SHA-256 so local and CI builds produce identical runtime layouts.

## Repository Layout

```text
MaaPetit/
├── agent/                  # Python 3.12 Agent: custom actions, vision, navigation, ONNX ctypes
│   ├── action/             # 11 modules registering 21 @agent_action handlers
│   ├── daily/              # Shared UI navigation, exploration loop, and daily helpers
│   ├── navigation/         # 5 modules: 3D beacon tracking, M-map return, S-curve turn servo
│   └── recognition/        # Custom recognition (maapetit.ui_template)
├── ai/                     # Zero-dependency stdio MCP server (mcp_server.py) and setup skill
├── build/                  # runtime.lock.json, resource-models.lock.json, update-mirrors.json
├── client/
│   ├── src/                # React 19 + TypeScript + Zustand UI and 3 offline workbenches
│   └── src-tauri/          # Rust host (mxu), HDR WGC CustomController, Axum web server
├── docs/                   # Bilingual documentation tree (zh-cn/, en-us/, images/, nav.json)
├── licenses/               # Upstream license texts (including MaaFramework LGPL-3.0)
├── options/                # Global option definitions (GameKeys.json, Runtime.json)
├── resource/               # MaaFramework bundle: pipeline/, model/, image/, i18n/
├── scripts/                # build.ps1, release.py, publish_release.py, incremental.py, mirror sync
├── tasks/                  # Modular task & preset schemas imported by interface.json
├── tests/                  # Standard-library Python unittest suite (19 test modules)
├── interface.json          # ProjectInterface v2 root manifest
├── requirements.txt        # Pinned Python runtime wheel versions
└── requirements.lock       # Pinned wheel versions with SHA-256 hashes
```

## Pinned Toolchain & Runtime Versions

| Component | Pinned Version | Source of Truth |
| --- | --- | --- |
| Target OS | Windows 10 / 11 x64 | `build/runtime.lock.json` (`windows-x86_64`) |
| Node.js | `24.13.0` | `.node-version` |
| pnpm | `10.28.0` | `client/package.json` (`packageManager`) |
| Rust (MSVC) | `1.99.0` | `rust-toolchain.toml` (`Cargo.lock`, `--locked`) |
| C++ Toolchain | Visual Studio 2022 + Windows SDK | Desktop development with C++ workload |
| Build-host Python | `>= 3.11` | Checked by `scripts/build.ps1` and `scripts/release.py` |
| Embedded Python | `3.12.10` | `build/runtime.lock.json` |
| MaaFramework SDK | `5.14.2` | `build/runtime.lock.json` |
| OCR Models | PP-OCRv6 small | `build/resource-models.lock.json` |

## Reading Path

1. [Architecture](architecture.md): Understand how the React frontend, Tauri Rust host, HDR WGC FP16 capture proxy, MaaFramework Tasker, Python Agent, local web server, and telemetry boundaries fit together.
2. [Rhythm Challenge Audio Recognition](rhythm-audio.md): Review WASAPI loopback capture, streaming A/W/D sound detection, chart generation, vision fallback, and the recording debug UI.
3. [Build & Packaging](build.md): Set up a Windows x64 build machine, run `scripts/build.ps1` actions, and hot-sync a compiled `MaaPetit.exe` locally.
4. [Custom Agent Guide](custom-agent.md): Add a new task, register `@agent_action` or `@agent_recognition` classes, handle `720p` coordinates and cooperative focus pauses, reuse `agent/navigation/`, and run CPU ONNX inference via `ort_ctypes`.
5. [Protocol Overview](../protocol/README.md): Look up exact keys in `interface.json`, `resource/pipeline/*.json`, and `ai/mcp_server.py`.
6. [Testing, CI & Release](testing-and-ci.md): Run `unittest` and `scripts/release.py check`, inspect GitHub Actions workflows, and review incremental patch generation and mirror speed-testing.
7. [Contributing & PR Guide](contributing.md) and [Documentation Guidelines](documentation-guidelines.md): Follow branch scope rules, three-file client version sync, in-game verification requirements, and bilingual doc parity rules.
