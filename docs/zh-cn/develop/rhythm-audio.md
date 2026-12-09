# 节奏挑战音频识别

MaaPetit 的「自动节奏挑战」默认使用游戏音频识别主持人示范动作，不再只依赖屏幕姿态。音频链路负责 LISTEN 段的谱面解析；开启音频后不再跑视觉姿态识别，也不做单轮视觉谱面兜底。进入挑战时只读一次屏幕 banner 作为入口，session 内不再截屏；LISTEN/PLAY 由 whoosh + 拍子时钟驱动，banner 不再逐帧匹配。关闭音频开关时才回到原有的视觉识别。

## 适用范围

- 进入星空街市阿莱舞台的「节奏挑战」后，常驻辅助检测到节奏挑战 banner 时启动一次会话。
- 开启音频识别时，每一轮 LISTEN 的 A/W/D 谱面来自主持人示范音效的模板匹配。
- 音频采集不可用或音频 whoosh 未覆盖当前小节时，这一轮没有谱面，不会切回视觉姿态解析；PLAY 期间会继续补入晚到的音符。采集初始化失败时整场退回视觉。
- PLAY 段只负责按谱面回放按键，不参与音频判定。

## 模块与职责

| 文件 | 职责 |
| --- | --- |
| `agent/rhythm_audio_capture.py` | WASAPI 默认渲染端点回环采集、重采样、环形缓冲、预卷、检测线程 |
| `agent/rhythm_audio.py` | 音频模板加载、流式检测器、离线分析、小节与回合组装 |
| `agent/rhythm_vision.py` | `run_rhythm_session` 的相位机、按键调度、音频谱面接入与视觉兜底 |
| `agent/daily/exploration.py` | 读取 `MaaPetit_Assist_Rhythm_Audio` 开关，启动/停止采集，记录降级日志 |
| `resource/audio/rhythm/` | `a.npy`、`w.npy`、`d.npy`、`whoosh.npy`、`countdown_beep.npy` |
| `tests/rhythm_audio_debug/` | 录屏调试 UI，用真实视频时间轴核对谱面 |
| `client/src/` | MXU 的「音频识别」二级开关与任务选项注入 |

## 运行链路

```text
WASAPI 默认渲染端点（共享模式 loopback）
  -> 48 kHz mono float32，设备不是 48 kHz 时流式重采样
  -> 20 ms 块，写入 6 s 环形缓冲（采集线程）
  -> begin_session() 回放缓冲尾部 2.6 s（预卷）
  -> 检测线程：300-6000 Hz 带通 -> A/W/D 模板 NCC -> 弱音 HPSS 复核
  -> 3-2-1 beep 给出 beat_period 与 beat_zero（拍子时钟）
  -> whoosh 模板标记 LISTEN 小节起点
  -> 外层只读一次 banner 进入；session 内不再截屏，拍子时钟驱动 LISTEN/PLAY（whoosh 只做初始锚点）
  -> 每个 PLAY 开始时取最新 whoosh 锚点（缺失时按上一个锚点 + 视觉 bar 外推），用实测 bar 过滤 listen 音符并吸附到拍子网格（每拍 4 格）
  -> 沿用原有 t_play + offset + replay_bias 调度与按键线程
```

采集线程只做格式转换和入环，检测线程独立消费，避免 HPSS 复核阻塞 WASAPI 读取。检测线程在检测到音符后立即写入检测器列表，`run_rhythm_session` 在 PLAY 期间持续读取新的音符，因此最后一个 LISTEN 音符即使晚于 PLAY 起点才检出，也不会丢失。

## 音频模板与检测

主持人示范音效是固定样本。`resource/audio/rhythm/` 保存 48 kHz 单声道模板：

- `a.npy`、`w.npy`、`d.npy`：0.40 s 窗口，A/W/D 示范音效。
- `whoosh.npy`：0.35 s，小节开始提示音。
- `countdown_beep.npy`：0.35 s，3-2-1 倒数提示音，主要用于离线分析和调试 UI 的曲目切分。

检测在 300-6000 Hz 带通信号上做归一化互相关。强音直接接受，弱音在 2 s 滚动窗口上做谐波/打击分离后复核，避免被持续音乐掩盖。

| 阈值 | 取值 | 作用 |
| --- | --- | --- |
| `RAW_ACCEPT` | A 0.55 / W 0.45 / D 0.55 | 原始 NCC 达到该值直接接受 |
| `RAW_FLOOR` | 0.40 | 低于该值不进入 HPSS 复核 |
| `HPSS_THR` | A 0.55 / W 0.50 / D 0.55 | HPSS 复核后的接受阈值 |
| `WHOOSH_THR` | 0.50 | 小节提示音检测阈值 |
| `COUNTDOWN_THR` | 0.60 | 倒数 beep 检测阈值，仅离线使用 |

A 模板的参考点比真实发声晚一个十六分音符，因此 `KEY_TIME_OFFSET["A"] = -0.1363`，W/D 不做偏移。

![A/W/D 模板的时域与频谱](../../images/rhythm-audio/audio-templates.png)

*0.40 s 窗、300-6000 Hz 的 A/W/D 模板。*

![逐采样 NCC 曲线](../../images/rhythm-audio/ncc-curves.png)

*一个小节的逐采样 NCC，虚线是视频姿态标签。*

![音符与背景分数分布](../../images/rhythm-audio/score-distribution.png)

*音符时刻与背景的分数分布，背景 p99.9 约为 0.36。*

![弱音 HPSS 复核](../../images/rhythm-audio/hpss-vs-raw.png)

*弱 W 的带通分数 0.44，HPSS 后 0.86。*

![其他角色按键的拒识](../../images/rhythm-audio/interference-rejection.png)

*其他角色的按键是另一套音色，模板分数 0.12 到 0.17。*

## 谱面与回放时序

- whoosh 标记 LISTEN 小节起点，PLAY 小节从 `whoosh + bar` 开始；小节只负责切回合，不再决定格子。
- 3-2-1 的三个 beep 等间隔，间隔即初始 `beat_period`，第一个 beep 为 `beat_zero`；网格按拍展开，每拍 `BEAT_SUBDIVISIONS = 4` 格。
- 倒数只有两个间隔，直接自由运行会漂移（实测同一首歌 699–709ms 的估计差会在十几秒内积累到约 200ms）。检测到两个 whoosh 后，用 `bar / 拍数` 重算 `beat_period`，并把 `beat_zero` 重新锚到最新 whoosh；倒数只负责拍数和初始相位。
- 每个回合的格数由 `beats = round(bar / beat_period)` 决定：4/4 和 4/2 都是 4 拍，16 格；2/4 是 8 格；3/4 是 12 格。4/2 那首只是小节更短，拍子结构不变。
- 默认 `bar = 2.181 s`；检测器在拿到两个 whoosh 后，用间隔中位数反推并更新 bar。
- 每个 PLAY 开始时，音频模式按当前 `t_listen` 和历史 bar 窗口取 listen 音符，不依赖单轮 whoosh；视觉链路才使用最新 whoosh 锚点。
- 过滤后的音符吸附到拍子网格（`beat_zero + k * beat_period / 4`），点击使用格点时间；没有 3-2-1 可用的中途进场才退回 `bar / 4` 的旧网格。吸附只消除检测抖动，不做全局硬时移。
- 只有**带 listen 音符的 whoosh**才用于建立合成 LISTEN/PLAY 相位的初始锚点；音乐里的 whoosh 形状误检不会创建空回合。锚定之后相位只跟拍子时钟走，**连续漏检 whoosh 不会中断 session**（音频谱面仍按当前 `t_listen` 窗口取音符）。
- session 结束由音频活动判定：连续 3 个小节没有检测到任何音符（庆祝/大厅）时 `banner_frame()` 返回 None，再按 4.2s 无 banner 超时退出；`banner_frame()` 返回 None 的帧同样参与该超时，不会静默空转。
- 单个异常小节间隔（漏检导致 2–3 倍 bar）会被剔除：音频模式用 `beat_period × 4`，视觉/无倒数时用最近几小节 bar 的中位数，修正 `t_listen` 后再取谱面；异常值不进入 `bar_durations`。
- 检测器的 `reset()` 会把 `bar` 恢复到默认值；视觉链路的 whoosh 缺失时仍按上一个锚点加 bar 外推，首轮/换曲不会因为漏检 whoosh 直接丢整轮。
- 音符偏移为 `note.t - whoosh`，与音频采集的绝对时钟无关，whoosh 与音符共用同一个采样计数。
- 音频与视觉的按键落点通过 `AUDIO_REPLAY_BIAS` 对齐。视觉链路为 `-0.055 s`，音频链路为 `-0.0175 s`，后者等于视觉 bias 加上姿态分类器约 37.5 ms 的滞后。
- PLAY 期间新检出的音符按 offset 插入待点击列表，插入位置不会早于已经点击的游标。

## 开关与降级

MXU 的「常驻辅助」弹窗里，「自动节奏挑战」卡片下方有一个「音频识别」二级开关：

- 默认开启；说明文案为「关闭后使用视觉识别，准确性可能降低。」
- 父开关关闭时，子开关置灰且不可操作。
- 子开关不参与「至少开启一个辅助功能」的判断，避免只开音频子项就启动空任务。
- 关闭后不启动 WASAPI 采集，任务走原有视觉路径，行为与加入音频前一致。

任务侧由 `tasks/Exploration.json` 的 `AssistRhythmAudio` 选项把 `Yes` / `No` 写入 `MaaPetit_Assist_Rhythm_Audio` 的 `custom_action_param.value`，agent 用 `_feature_enabled` 读取，默认值为 `True`。

降级顺序：

1. 采集初始化失败或默认渲染端点不可用：记录日志，整个任务使用视觉识别。
2. 某一轮没有可用 whoosh，或 whoosh 距离视觉 `t_listen` 超过 1.5 s：这一轮没有谱面，不会切回视觉姿态解析；PLAY 期间继续等待晚到音符。
3. 音频检出部分音符：这一轮以音频谱面为准，PLAY 期间继续补入晚到的音符。

## 关键参数

| 参数 | 取值 | 位置 | 说明 |
| --- | --- | --- | --- |
| `SR` | 48000 | `rhythm_audio.py` | 检测采样率 |
| `BAND` | 300-6000 Hz | `rhythm_audio.py` | 检测带通 |
| `HOP` | 960 采样（20 ms） | `rhythm_audio.py` | 流式块长 |
| `DEFAULT_BAR` | 2.181 s | `rhythm_audio.py` | 首轮小节时长，之后按 whoosh 间隔更新 |
| `BEAT_SUBDIVISIONS` | 4 | `rhythm_audio.py` | 每拍格数；4/4 与 4/2 每小节 16 格 |
| `COUNTDOWN_MIN_GAP` / `COUNTDOWN_MAX_GAP` | 0.30 / 1.00 s | `rhythm_audio.py` | 3-2-1 beep 间隔范围，覆盖不同曲速 |
| `GRID_PHASE_SEC` | 0.0 s | `rhythm_audio.py` | 无 3-2-1 时 bar 网格的相位校准 |
| `WHOOSH_MIN_GAP` | 3.0 s | `rhythm_audio.py` | 两个 whoosh 的最小间隔 |
| `PREROLL_SEC` | 2.6 s | `rhythm_audio_capture.py` | 会话开始时回放的缓冲长度 |
| `RING_SEC` | 6.0 s | `rhythm_audio_capture.py` | 采集环形缓冲长度 |
| `PHASE_END_SILENCE_BARS` | 3.0 | `rhythm_audio_capture.py` | 连续多少个 bar 没有音符才判定 session 结束 |
| `_BUFFER_HNS` | 200 ms | `rhythm_audio_capture.py` | WASAPI 共享模式引擎缓冲 |
| `DEFAULT_REPLAY_BIAS` | -0.055 s | `rhythm_vision.py` | 视觉链路按键提前量 |
| `AUDIO_REPLAY_BIAS` | -0.0175 s | `rhythm_vision.py` | 音频链路按键提前量 |

采样率不是 48 kHz 时，采集线程会先做低通（设备采样率高于 48 kHz 时）再线性重采样。音频检测单核占用约 8%，采集线程空闲时约 1%，只在节奏挑战会话期间有明显开销。

## 调试 UI

`tests/rhythm_audio_debug/` 用一段录屏回放真实时间轴，把音频模块检出的音符画在 L 行上，用来核对「模块认为的谱面」和视频里主持人的动作。

在仓库根目录执行，不带任何参数也能启动：

```bash
python -m tests.rhythm_audio_debug
```

启动后不会自动弹文件选择框，视频区域本身是「点击选择录屏」大按钮；选中并加载成功后按钮消失。工具栏的「打开视频…」可以在已加载后随时切换。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--video` | 无 | 启动即加载该录屏 |
| `--audio` | 自动抽取 | 复用已抽好的 48 kHz 单声道 WAV |
| `--ffmpeg` | 自动查找 | 显式指定 ffmpeg，查找顺序为 PATH、`3rd/` 便携版、`imageio-ffmpeg` |
| `--bar` | 自动 | 强制小节时长 |
| `--start` | 第一轮前 0.5 s | 加载后跳到的秒数 |
| `--check` | 关闭 | 只分析并打印 L 表，不开窗口，必须配合 `--video` |

首次加载会在视频同目录生成 `<视频名>_rhythm_debug/`，包含 48 kHz 单声道 WAV 和 960x540@30 的预览代理。视频按时间戳逐帧 seek，长时间播放不会逐渐跑在时间轴前面。

![调试 UI 截图](../../images/rhythm-audio/debug-ui.png)

*困难局 S2 R02，L 行显示十六分格与检出的音符。*

时间轴只用 L 行：PLAY 段音频在多人或干扰环境下很乱，不参与判定。`grid phase` 可以平移十六分格，`view rounds` 控制可见回合数，0 表示显示全部。

## 测试与验证

```bash
python -m unittest discover -s tests -p "test_rhythm_*.py"
```

当前共 45 项测试：

- `test_rhythm_audio.py`：模板、重采样、HPSS、NCC、回合字符串、曲目切分、bar 重置、3-2-1 拍子时钟与动态格数等 15 项。
- `test_rhythm_audio_capture.py`：格式解析、PCM/浮点转换、44.1 kHz 流式重采样、实测 bar 过滤、whoosh 缺失外推、格点去重、拍子重锚、无截屏 banner 相位，以及 whoosh 连续漏检时相位不中断等 11 项。
- `test_rhythm_vision.py`：视觉解析、调度、音频谱面替换/晚到音符补入、音频独占模式、异常小节剔除与合成帧中断退出等 19 项。

离线验证使用困难局 59 s 录屏，谱面 13/13 回合、47 个音符与手工核对表逐格一致。流式链路另用系统回放 `whoosh.npy` 和 `a.npy` 验证，检测到 1 个 whoosh 和 1 个 A，原始分数 0.67。

## 限制与排障

- 采集的是 Windows 默认渲染端点。如果游戏输出到非默认设备，音频会静默或来自其他设备；采集初始化失败时整场退回视觉。
- `AUDIO_REPLAY_BIAS` 是让两条链路落点一致的初始值，实机多局后可以按判定结果微调。
- A 的 -136.3 ms 是在当前音效和一首困难曲上校准的；游戏更换音效后需要重新生成模板并复核该偏移。
- 模板来自当前游戏版本。版本更新更换音效后，按 `resource/audio/rhythm/README.md` 的说明重建。
- 3-2-1 必须落在采集环形缓冲内；中途进场没有倒数时退回 `bar / 4` 的旧网格，精度会下降。
- 4/2 那首只是小节更短，`beats = round(bar / beat_period)` 会自然得到更少的拍/小节，不需要单独拍号表。
- 6/8 暂不支持：它的拍是附点四分，每拍 3 格，需要 `BEAT_SUBDIVISIONS = 3` 和不同的拍的相位；短时间不做。
- 进入挑战仍需要一次视觉 banner；进入后的 session 不截屏，LISTEN/PLAY 和结束都由 whoosh/拍子时钟驱动，结束后主循环继续其它辅助。
- 音频模式下谱面完全来自音频，banner 只用于入口；关闭音频开关或不希望使用音频时走原有视觉链路。
- 如果日志出现「音频采集不可用」或「使用视觉识别」，先检查系统默认输出设备、游戏是否静音，以及 MXU 的「音频识别」开关是否开启。

## 源码索引

- `agent/rhythm_audio.py`：`RhythmAudioDetector`、`analyze`、`build_rounds`。
- `agent/rhythm_audio_capture.py`：`WasapiLoopback`、`RhythmAudioRuntime`。
- `agent/rhythm_vision.py`：`run_rhythm_session`、`parse_listen_notes`。
- `agent/daily/exploration.py`：`_feature_enabled("MaaPetit_Assist_Rhythm_Audio", True)`。
- `tasks/Exploration.json`：`AssistRhythmAudio` 选项。
- `tests/rhythm_audio_debug/README.md`：调试 UI 的详细说明。
