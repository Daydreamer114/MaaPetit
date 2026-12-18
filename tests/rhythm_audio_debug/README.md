# 节奏挑战调试 UI

用一段录屏核对预编码谱库：把 `charts.json` 里的谱面对齐到录屏，逐轮显示每个音选了哪个键、检测器听到了什么，并可以直接在时间轴上修改谱面。

每张谱固定节奏和每轮的同键关系（`pattern` 里同一字母的音按同一个键），按键每轮随机。所以每轮只需要判断 X/Y/Z 各是 A/W/D 中的哪个。

![调试 UI 截图](../../docs/images/rhythm-audio/debug-ui.png)

## 依赖

复用项目的 uv 环境（numpy、opencv），另外需要：

- tkinter（Windows 的 CPython 3.12 自带）；
- ffmpeg，用于抽取音频和生成预览代理。查找顺序为 `--ffmpeg`、PATH、`imageio-ffmpeg`，以及仓库和上三级目录里的 `3rd/rhythm-audio-lab/tools/*/bin/ffmpeg.exe`。没有 ffmpeg 时用 `uv run --with imageio-ffmpeg` 临时带上，不改动项目依赖；
- 播放用 Windows 自带的 waveOut（winmm），不需要额外的包。

## 用法

在仓库根目录执行；不带参数也能启动，视频区就是「点击选择录屏」按钮：

```bash
uv run python -m tests.rhythm_audio_debug

# 打开录屏并指定谱库
uv run python -m tests.rhythm_audio_debug --video "path/to/recording.mp4" --charts "path/to/charts.json"

# 不开窗口，只打印谱面识别、逐轮选键和待核对清单
uv run python -m tests.rhythm_audio_debug --check --video "path/to/recording.mp4"

# 跳到 151 s，截图后退出（游戏画面模糊处理）
uv run python -m tests.rhythm_audio_debug --video "path/to/recording.mp4" --start 151 --snapshot ui.png
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--video` | 无 | 启动即加载该录屏 |
| `--audio` | 自动 | 指定音频：WAV 直接用，其它格式经 ffmpeg 转换 |
| `--charts` | 自动查找 | 谱库；依次找 `resource/audio/rhythm/charts.json`，以及仓库和上三级目录里的 `.build/rhythm-charts/charts.json`、`rhythm-charts/charts.json` |
| `--ffmpeg` | 自动查找 | 显式指定 ffmpeg |
| `--bar` | 自动 | 强制检测器的小节时长（秒），默认由 whoosh 间隔推算 |
| `--start` | 第一轮前 0.5 s | 加载后跳到的秒数 |
| `--check` | 关闭 | 只打印，不开窗口；必须配合 `--video` |
| `--snapshot` | 无 | 加载后把窗口截成 PNG 并退出，游戏画面模糊处理 |

录屏没有音轨时（例如音视频分开下载的 mp4），自动改用同目录同名的 `.m4a`、`.aac`、`.mp3`、`.opus`、`.ogg`、`.flac` 或 `.wav`。

## 谱库

```json
{
 "version": 1,
 "about": "…",
 "charts": [
  {"song": "星空漫游指北", "level": "hard", "bar": 2.1818,
   "count_in": [-2.97, -1.95, -0.97],
   "rounds": [{"slots": [0, 3, 6, 8], "pattern": "XYXY"}]}
 ]
}
```

- 谱面编号就是在 `charts` 里的顺序（从 1 起）；`level` 为 `easy`、`normal` 或 `hard`。
- `slots` 以十六分为单位，可以带 .5（半格）。第 s 格在该轮 LISTEN whoosh 之后 `(s + 4) × bar / 16` 秒响起，即 0 格是 whoosh 后的第一拍；玩家在一个小节后重复。
- `pattern` 与 `slots` 一一对应，同一字母按同一个键。
- 可选 `unsure`：需要人工核对的格。
- `count_in`：3-2-1 倒数相对第一个 whoosh 的拍数。
- 不认识的字段原样保留。

## 识别与选键

1. 检测器对整段音频算出 A/W/D 的模板匹配曲线和 whoosh 曲线，再挑出音符，与运行时是同一套模板和参数（`rhythm_audio.key_curves`、`notes_from_curves`）。
2. 每张谱的音符、LISTEN 窗口和回合起点在 5 ms 网格上与检出做互相关，取得分最高、互不重叠的谱面；命中至少 max(6, 期望音数的一半) 且 F1 ≥ 0.5 才接受。
3. 用命中的音符和 whoosh 峰做最小二乘，拟合起点和小节长度，残差超过 25 ms 的点不参与。
4. 每轮选键：每个音在格点附近 ±0.35 个十六分内取各键曲线的最大值，枚举 X/Y/Z 到 A/W/D 的所有一一对应，取总分最高者。「余量」是最佳与次佳分配的分差。

谱面选择框默认「自动识别」，也可以手动选一张谱强制按它对齐。录屏文件名形如 `NN - 曲名-难度节奏.mp4` 时，识别结果和文件名不一致会显示 ⚠。

## 界面

- 顶栏：打开录屏、打开谱库、保存谱库、编辑谱面开关、谱面选择和识别结果。
- 右侧「当前回合」：谱面与轮次、LISTEN 时刻与小节长度、同键 pattern·余量·次选，三行对照（谱面 X/Y/Z、按键、检出）和逐音 A/W/D 得分表。
- 「选中音符」：点时间轴上的音符查看三键得分和检出；编辑模式下可改组、切换待核对、删除。
- 「待核对清单」：按时间排列，选中即跳到该轮；N/P 上下切换。
- 播放条：上一轮、播放、下一轮、循环本轮、进度条、速度、提示音、视野（显示几轮，0 = 全部）。
- 时间轴：
  - 谱面行：颜色是本轮选中的键（红 A、绿 W、蓝 D）。实心表示检出且同键，黄角表示检测器听到的是别的键，浅色表示没检出但该键得分不低于 0.40，空心表示没有证据；橙色虚框加「?」是谱上标记的待核对，「½」是半格，「•」是未保存的修改；PLAY 段的虚线框是玩家要按的位置。
  - 检出行：检测器挑出的音符，底部带黄脚的不在谱上。
  - 证据行：A/W/D 三条匹配曲线和灰色的 whoosh 曲线，虚线是 0.5。
  - 点击空白处跳转，点击音符选中。

待核对清单的类型：

| 类型 | 含义 |
| --- | --- |
| 待核对 | 谱上标记了 `unsure` 的音 |
| 半拍 | 落在半格（三十二分）上的音 |
| 听不到 | 没有检出，三个键的得分都低于 0.30 |
| 方向 | 检测器听到的键和按同键关系选出的键不同 |
| 多出 | LISTEN 窗口里有得分不低于 0.50 的检出不在谱上 |
| 分配 | 本轮余量低于 0.15 |

## 播放

- 进度条和时间轴跟随声卡的播放位置。
- 速度 1×、0.75×、0.5×；降速时音调随之降低。
- 提示音：「示范」在谱面音符处叠加提示音，「示范+按键」再加上玩家应按的位置；A、W、D 三种音高不同。
- 循环本轮：反复播放当前回合的 LISTEN 和 PLAY。

## 编辑谱面

打开「编辑谱面」（E）后：

- 点击 LISTEN 段的空格加音，按住 Shift 落在半格；
- 右键音符循环改组；
- 选中音符后按 X/Y/Z 改组、U 切换待核对、Delete 删除。

每次改动立即重新计算本轮选键和待核对清单，标题栏出现 `*`。Ctrl+S 保存：第一次保存把原文件留作 `charts.json.bak`，之后整文件原子替换，并把每轮的组名按出现顺序重排（如 `YXY` 存为 `XYX`）。有未保存的改动时关闭窗口或换谱库会先询问。

## 快捷键

| 按键 | 作用 |
| --- | --- |
| Space | 播放 / 暂停 |
| ← / → | 上一轮 / 下一轮 |
| Shift + ← / → | 后退 / 前进 0.1 s |
| L | 循环本轮 |
| N / P | 下一个 / 上一个待核对项 |
| H | 切换提示音 |
| 1 / 2 | 1× / 0.5× 速度 |
| E | 编辑谱面开关 |
| X / Y / Z | 改组（编辑模式） |
| U | 切换待核对（编辑模式） |
| Delete | 删除选中的音（编辑模式） |
| Ctrl + S | 保存谱库 |

## 缓存

首次加载会在视频同目录创建 `<视频名>_rhythm_debug/`：

- `audio_48k_mono.wav`：抽取的音频；
- `proxy_960_30.mp4`：预览代理（4K120 直接解码太慢）。

录屏或同名音频比缓存新时自动重建；删掉该目录也会重建。

## 文件

- `app.py`：窗口、播放、编辑和 `--check`、`--snapshot`。
- `charts.py`：谱库读写、谱面识别与对齐、逐轮选键、待核对规则。
- `analysis.py`：加载录屏、跑检测器、找谱库。
- `timeline.py`：三行时间轴。
- `player.py`：waveOut 播放与提示音。
- `media.py`、`video.py`：ffmpeg、音频缓存、预览代理和取帧。
- `snapshot.py`：把窗口截成图片。

## 说明

- 录屏画面带玩家昵称和 UID，截图或分享前先遮挡；`--snapshot` 会自动模糊游戏画面。
- 这个目录不是测试，pytest 不会收集其中的文件。
