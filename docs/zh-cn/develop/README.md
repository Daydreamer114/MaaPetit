# 开发者导览

MaaPetit 面向《星布谷地》（Petit Planet）Windows 客户端，由 Tauri 2 桌面宿主（基于 MXU 定制）、MaaFramework 视觉调度核心和 Python 3.12 Agent 组成。本目录面向参与功能开发、缺陷修复、客户端构建与文档维护的贡献者。

## 仓库目录结构

```text
MaaPetit/
|-- interface.json            # MaaFramework ProjectInterface v2 主清单与项目版本号
|-- tasks/                    # 模块化任务、预任务与内置预设定义（*.json）
|-- options/                  # 全局游戏键位、对话策略与窗口失焦/画面配置（*.json）
|-- resource/
|   |-- i18n/                 # 任务与选项的多语言字典（zh_cn.json / en_us.json）
|   |-- image/                # UI 模板匹配素材
|   |-- model/                # PP-OCRv6 small 模型及鱼影检测、海岸分割 ONNX 模型
|   `-- pipeline/             # MaaFramework 流水线节点定义（5 个 JSON 文件）
|-- agent/
|   |-- main.py               # AgentServer 进程入口与动作/识别器集中导入
|   |-- registration.py       # @agent_action / @agent_recognition 装饰器与异常留证
|   |-- action/               # 11 个自定义动作模块（日常、钓鱼、做菜、常驻辅助、启停）
|   |-- recognition/          # 自定义 UI 亮色/HSV 模板识别器（ui_template.py）
|   |-- navigation/           # 3D 信标导航、M 图定位返海与平滑掉头伺服（5 个模块）
|   |-- daily/                # 日常运行时封装、游戏日时钟与 UI 辅助
|   `-- *.py                  # task_control、mouse_guard、ort_ctypes、视觉与遥测基础设施
|-- client/
|   |-- src/                  # React 19 + TypeScript + Zustand 桌面与 Web 共用前端
|   `-- src-tauri/            # Rust 宿主（mxu）、HDR WGC 色调映射控制器、Axum Web 服务
|-- ai/
|   |-- mcp_server.py         # 零第三方依赖的 stdio MCP 配置辅助服务器（8 个工具）
|   `-- skills/maapetit-setup/# 供用户复制到外部 AI 客户端的首次配置引导技能
|-- build/                    # 运行时依赖锁、OCR 模型哈希锁与在线更新镜像配置
|-- scripts/                  # PowerShell 构建入口、源码校验、增量补丁与发布同步脚本
|-- tests/                    # Python 标准库 unittest 测试套件
|-- docs/                     # 双语文档树（zh-cn/、en-us/）、共享截图（images/）与 nav.json
`-- licenses/                 # 上游开源组件许可证原文
```

## 固定工具链与核心版本

为保证本地开发构建与 GitHub Actions 发行包字节级行为一致，仓库通过版本文件与锁文件固定了以下工具链：

| 组件 | 锁定版本 | 锁定位置 | 说明 |
| --- | --- | --- | --- |
| 目标平台 | Windows 10 / 11 x64 | `build/runtime.lock.json` | Win32 控制器、WGC 截图与 `WH_MOUSE_LL` 钩子依赖 Windows API |
| Node.js | `24.13.0` | `.node-version` | `scripts/build.ps1` 构建前端前强制核对主次补丁版本 |
| pnpm | `10.28.0` | `client/package.json` (`packageManager`) | 构建脚本自动安装到 `.build/build-tools/` 并启用 `--frozen-lockfile` |
| Rust 工具链 | `1.99.0` (MSVC) | `rust-toolchain.toml` | Tauri 桌面端构建启用 `Cargo.lock` 与 `--locked` |
| 构建机 Python | `>= 3.11` | `scripts/build.ps1` | 仅用标准库运行 `scripts/release.py` |
| 内嵌运行包 Python | `3.12.10` | `build/runtime.lock.json` | 发行包自带独立 `python-3.12.10-embed-amd64.zip`，直接展开锁定 wheels |
| MaaFramework SDK | `5.14.2` | `build/runtime.lock.json` | Python `maafw` wheel 与原生 DLL 均为 `5.14.2`；Rust 绑定 `maa-framework 1.22.0` |
| 前端框架 | React `19.1.0` + Vite `7.0.4` | `client/package.json` | 配合 Tailwind CSS `4.1.18` 与 Zustand `5.0.10` |

## 阅读路径指引

按你要处理的具体工作选择对应文档：

- **理清进程边界、HDR 截图管线、Web 远程服务与隐私脱敏规则**：先读 [系统架构](architecture.md)。
- **了解节奏挑战的音频采集、谱面检测、视觉兜底与调试 UI**：阅读 [节奏挑战音频识别](rhythm-audio.md)。
- **在本地搭环境、编译前端或热更新根目录 `MaaPetit.exe`**：阅读 [本地构建与打包](build.md)。
- **新增自动化任务、编写 Python 自定义动作、调用寻路或 ONNX 模型**：阅读 [Agent 扩展开发](custom-agent.md)，并配合查阅 [Interface 与任务配置](../protocol/interface-schema.md) 及 [Pipeline 与模型约定](../protocol/pipeline-schema.md)。
- **运行本地单元测试、排查 CI 失败、了解发版与增量补丁机制**：阅读 [测试、CI 与发布](testing-and-ci.md)。
- **准备提交 Pull Request、核对三端版本号与更新日志格式**：阅读 [参与贡献与 PR 指南](contributing.md)。
- **修改使用手册、开发文档或 `docs/nav.json` 导航树**：阅读 [文档编写规范](documentation-guidelines.md)。
