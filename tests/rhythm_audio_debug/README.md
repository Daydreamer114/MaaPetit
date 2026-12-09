# 节奏挑战音频调试 UI

用一段录屏回放，把 `agent/rhythm_audio.py` 的检出结果按 **L / P** 两行画在同一条时间轴上，方便逐格核对音频模块。

```
时间轴 ──────────────────────────────────────────────────────►
        round 1                          round 2
        | listen bar | play bar |        | listen bar | play bar |
L 行    | ██ 音符 ██ |   (空)   |        | ██ 音符 ██ |   (空)   |
P 行    |   (空)     | ██ 音符 ██ |      |   (空)     | ██ 音符 ██ |
        ▲ 播放头贯穿两行
```

- 每个 round 固定两段：前半 LISTEN、后半 PLAY。
- L 行只在 LISTEN 半段画 16 分格和音符，PLAY 半段是暗色空块；P 行相反。
- 这样两行严格对齐，空的另一半就是对方的位置。

## 依赖

项目本身只依赖 numpy / scipy / opencv；本目录额外需要：

- Python 3.12（自带 tkinter）；
- ffmpeg（抽音频、生成 960×540@30 预览代理）。可 `winget install Gyan.FFmpeg`，或
  `pip install -r tests/rhythm_audio_debug/requirements.txt` 用 `imageio-ffmpeg` 的 wheel。

## 用法

```bash
# 打开录屏（自动抽音频 + 生成代理，缓存在视频旁边）
python -m tests.rhythm_audio_debug --video "path/to/recording.mp4"

# 已经抽过音频时直接复用
python -m tests.rhythm_audio_debug --video "path/to/recording.mp4" --audio "path/to/audio.wav"

# 指定 ffmpeg
python -m tests.rhythm_audio_debug --video ... --ffmpeg "C:/ffmpeg/bin/ffmpeg.exe"

# 只跑分析并打印 L/P 表（不开窗口）
python -m tests.rhythm_audio_debug --check --video "path/to/recording.mp4"

# 直接跳到指定秒数（例如困难局 120.5s）
python -m tests.rhythm_audio_debug --video ... --start 120.5
```

## 界面

- 顶部：视频画面。
- 中间：播放/暂停、上/下一格、进度条、倍速（0.5×/1×/2×）。
- 下方：L/P 两行时间轴；点击任意位置跳转。
- `grid phase (s)`：平移 16 分格线（默认 0），用来肉眼确认音符是否落格。
- `view rounds`：时间轴显示多少个回合（默认 4，0 = 全部）；播放头移出视野会自动跟随。
- 底部状态栏：当前时间、round、阶段、附近音符的 key/score/source。

## 缓存

首次加载会在视频同目录创建 `<视频名>_rhythm_debug/`：

- `audio_48k_mono.wav`：抽取的音频；
- `proxy_960_30.mp4`：预览代理（4K120 直接解码太慢）。

删掉该目录即可强制重建。

## 说明

- P 行只用于对照；实际部署时 play 段音频会很乱，不参与判定。
- 分析结果来自 `agent/rhythm_audio.py`，与运行时模块是同一套参数（阈值、A −136.3 ms、16 分格）。
- 这个目录不是 unittest；不会被 `python -m unittest discover` 收集。
