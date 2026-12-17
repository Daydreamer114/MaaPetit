# 节奏挑战音频调试 UI

用一段录屏回放，把 `src/maapetit/agent/rhythm_audio.py` 的检出结果画在 **L** 行上，方便逐格核对音频模块。

```text
时间轴 ──────────────────────────────────────────────────────►
        round 1                          round 2
        | listen bar | play bar |        | listen bar | play bar |
L 行    | ██ 音符 ██ |   (空)   |        | ██ 音符 ██ |   (空)   |
        ▲ 播放头
```

- 每个 round 固定两段：前半 LISTEN、后半 PLAY。
- 只在 LISTEN 半段画拍子格线和音符，PLAY 半段是暗色空块，保证 x 轴仍和视频时间一致。
- 自动用 3-2-1 倒数（以及长间隔）切分曲目；每首曲子从 **R01** 重新计数，标签形如 `S2 R01`。
- 没有 P 行：PLAY 段音频很乱，不参与判定。

## 依赖

调试 UI 复用项目的 uv 环境（numpy、opencv），另外需要：

- tkinter（Windows 的 CPython 3.12 自带）；
- ffmpeg，用于抽取音频和生成 960×540@30 预览代理。查找顺序为 `--ffmpeg`、PATH、`imageio-ffmpeg`、`3rd/rhythm-audio-lab/tools/*/bin/ffmpeg.exe`。没有 ffmpeg 时，可以用 `uv run --with imageio-ffmpeg` 临时带上 `imageio-ffmpeg` 的 wheel，不改动项目依赖。

## 用法

在仓库根目录执行；**不带任何参数也能启动**：

```bash
# 完全无参：不会弹文件框，视频区域就是「点击选择录屏」大按钮
uv run python -m tests.rhythm_audio_debug

# 本机没有 ffmpeg 时，临时带上 imageio-ffmpeg
uv run --with imageio-ffmpeg python -m tests.rhythm_audio_debug

# 直接打开指定录屏（自动抽音频 + 生成代理，缓存在视频旁边）
uv run python -m tests.rhythm_audio_debug --video "path/to/recording.mp4"

# 已经抽过音频时直接复用
uv run python -m tests.rhythm_audio_debug --video "path/to/recording.mp4" --audio "path/to/audio.wav"

# 指定 ffmpeg
uv run python -m tests.rhythm_audio_debug --video ... --ffmpeg "C:/ffmpeg/bin/ffmpeg.exe"

# 只跑分析并打印 L 表（不开窗口）
uv run python -m tests.rhythm_audio_debug --check --video "path/to/recording.mp4"

# 直接跳到指定秒数（例如困难局 120.5s）
uv run python -m tests.rhythm_audio_debug --video ... --start 120.5
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--video` | 无 | 启动即加载该录屏；省略则显示大按钮，点击后再选文件 |
| `--audio` | 自动抽取 | 复用已抽好的 48 kHz 单声道 WAV |
| `--ffmpeg` | 自动查找 | 显式指定 ffmpeg |
| `--bar` | 自动 | 强制小节时长（秒）；默认由 whoosh 间隔推算 |
| `--start` | 第一轮前 0.5 s | 加载后跳到的秒数 |
| `--check` | 关闭 | 只分析并打印 L 表，不开窗口；必须配合 `--video` |

启动参数和默认值也写在 `app.py` 顶部的模块 docstring 里；可视参数在 `timeline.py`（`DEFAULT_VIEW_ROUNDS`、边距、行高），检测阈值在 `src/maapetit/agent/rhythm_audio.py`。

## 界面

- 顶部：视频画面；还没选视频时整个区域就是「点击选择录屏」大按钮，选中并加载后按钮消失。
- 中间：「打开视频…」（随时切换）、播放/暂停、上/下一格、进度条、倍速（0.5×/1×/2×）。
- 下方：L 行时间轴；点击任意位置跳转。
- `grid phase (s)`：平移拍子格线（默认取 `rhythm_audio.GRID_PHASE_SEC`，当前为 0），用来肉眼确认音符是否落格。
- 谱面音符已吸附到拍子网格（每拍 4 格；4/4 与 4/2 为 16 格/小节），所以正常情况下音符应正落在格线上。
- `view rounds`：时间轴显示多少个回合（默认 4，0 = 全部）；播放头移出视野会自动跟随。
- 底部状态栏：当前时间、round、阶段、附近音符的 key/score/source。

## 缓存

首次加载会在视频同目录创建 `<视频名>_rhythm_debug/`：

- `audio_48k_mono.wav`：抽取的音频；
- `proxy_960_30.mp4`：预览代理（4K120 直接解码太慢）。

删掉该目录即可强制重建。

## 说明

- 视频按时间戳逐帧 seek，播放时不会逐渐跑在时间轴前面。
- 分析结果来自 `src/maapetit/agent/rhythm_audio.py`，与运行时模块是同一套参数（阈值、A −136.3 ms、拍子网格）。
- 录屏画面带玩家昵称和 UID，截图或分享前先遮挡。
- 这个目录不是测试，pytest 不会收集其中的文件。
