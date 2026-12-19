# 节奏挑战音频识别

「自动节奏挑战」默认用游戏音频识别主持人的示范动作。开启音频时，谱面只来自音频：不跑视觉姿态识别，也不按轮退回视觉谱面。进入挑战时读一次屏幕上的 banner 作为入口；进入后整场不再截屏，LISTEN/PLAY 由 whoosh 提示音和拍子时钟驱动。关闭「音频识别」开关时，走原有的视觉识别。

## 适用范围

- 进入星空街市阿莱舞台的「节奏挑战」后，常驻辅助检测到节奏挑战 banner 时启动一场会话。
- 开启音频识别时，每一轮 LISTEN 的 A/W/D 谱面来自主持人示范音效的模板匹配。
- 某一轮没有检出音符时，这一轮没有谱面，不会切回视觉姿态解析；PLAY 期间会继续补入晚到的音符。音频会话启动失败时，这一场改用视觉识别。
- PLAY 段只按谱面回放按键，这段音频不参与判定。

## 模块与职责

| 文件 | 职责 |
| --- | --- |
| `src/maapetit/agent/rhythm_dsp.py` | 检测用到的信号处理（NumPy 实现，不依赖 scipy）：Butterworth 滤波器、overlap-save 流式滤波、分块频域相关、多相重采样、HPSS、峰值查找与 WAV 读取 |
| `src/maapetit/agent/rhythm_audio.py` | 模板加载、流式检测器、离线分析、小节与回合组装 |
| `src/maapetit/agent/game_audio.py` | 共享的游戏音频采集 `GameAudioCapture`（见 [游戏音频采集](game-audio.md)）：游戏进程回环或系统回环，48 kHz 单声道 20 ms 块与最近 6 s 历史 |
| `src/maapetit/agent/rhythm_audio_runtime.py` | 读取游戏音频、预卷、检测线程、拍子时钟与 LISTEN/PLAY 相位 |
| `src/maapetit/agent/rhythm_vision.py` | `run_rhythm_session` 的相位机与按键调度，`RhythmAudioSource` 接口与音频谱面接入 |
| `src/maapetit/agent/daily/exploration.py` | 读取 `MaaPetit_Assist_Rhythm_Audio`，按游戏窗口所属进程启动和停止采集，记录降级日志 |
| `resource/audio/rhythm/` | `a.npy`、`w.npy`、`d.npy`、`whoosh.npy`、`countdown_beep.npy`，以及 24 张预编码谱面 `charts.json` |
| `tests/rhythm_audio_debug/` | 录屏调试 UI：把预编码谱库对齐到录屏，核对逐轮选键并编辑谱面 |
| `client/src/components/ResidentAssistModal.tsx` | 「自动节奏挑战」卡片里的「音频识别」开关 |

## 运行链路

```text
GameAudioCapture：游戏进程回环（系统不支持时为默认播放设备的系统回环）
  -> 48 kHz 单声道 20 ms 块，保留最近 6 s（采集线程）
  -> begin_session() 建立读游标，先回放最近 2.6 s（预卷），再跟读新块
  -> 检测线程：300-6000 Hz 带通 -> A/W/D 与 whoosh 模板 NCC -> 弱音 HPSS 复核
  -> 3-2-1 倒数 beep 给出初始 beat_period 与 beat_zero（拍子时钟）
  -> whoosh 标记 LISTEN 小节起点；每个新的有效 whoosh 以递减权重（0.3 到 0.01）融合进拍长
  -> banner_phase() 从首个有效 whoosh 起用拍子时钟给出 LISTEN/PLAY，有效 whoosh 在 0.3 s 容差内重锚相位
  -> 每个 PLAY 开始时从拍子时钟的 LISTEN 起点按 whoosh 推导的 bar 取 LISTEN 音符，吸附到拍子网格（每拍 4 格）
  -> 按键排程使用 whoosh 拟合出的标准 bar，修正合成相位间隔的抖动
  -> 沿用 t_play + offset + replay_bias 的调度与按键
```

采集线程只做格式转换和切块，检测线程用自己的读游标独立消费，HPSS 复核不会阻塞采集。采集丢失的音频（`gap` 或读游标落后被覆盖的块）按 `position` 以静音补进检测器，最多补到检测器回看的 2 s（HPSS 复核窗口），紧随其后的检测时间仍然正确；3-2-1 也在补齐静音的同一条时间轴上搜索。检测线程检出音符后立即写入检测器列表，`run_rhythm_session` 在 PLAY 期间持续读取新的音符，所以最后一个 LISTEN 音符即使在 PLAY 开始后才检出，也不会丢。

## 音频模板与检测

主持人示范音效是固定样本。`resource/audio/rhythm/` 保存 48 kHz 单声道模板：

- `a.npy`、`w.npy`、`d.npy`：0.40 s 窗口的 A/W/D 示范音效。
- `whoosh.npy`：0.35 s 的小节开始提示音。
- `countdown_beep.npy`：0.35 s 的 3-2-1 倒数提示音，用于拍子时钟和离线分析的曲目切分。

检测在 300-6000 Hz 带通信号上做归一化互相关（NCC）。强音直接接受，弱音在 2 s 窗口上做谐波/打击分离（HPSS）后复核，避免被持续的音乐掩盖。

| 阈值 | 取值 | 作用 |
| --- | --- | --- |
| `RAW_ACCEPT` | A 0.55 / W 0.45 / D 0.55 | 带通 NCC 达到该值直接接受 |
| `RAW_FLOOR` | 0.40 | 低于该值不进入 HPSS 复核 |
| `HPSS_THR` | A 0.55 / W 0.50 / D 0.55 | HPSS 复核后的接受阈值 |
| `WHOOSH_THR` | 0.50 | 小节提示音的检测阈值 |
| `COUNTDOWN_THR` | 0.60 | 倒数 beep 的检测阈值 |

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

## 信号处理与性能

检测用到的信号处理都在 `rhythm_dsp.py` 里用 NumPy 实现，项目不依赖 scipy。每个函数对应一个 scipy 函数，在 `tests/test_rhythm_dsp.py` 里与 scipy 生成的参考数据比对，误差在 1e-12（相对输入幅度）以内：

| `rhythm_dsp.py` | 对应的 scipy 函数 | 做法 |
| --- | --- | --- |
| `butter_zpk`、`butter_impulse_response` | `signal.butter`、`signal.sosfilt` | 由零极点直接求冲激响应，截断到衰减至 1e-13 以下，滤波改为 FIR 卷积 |
| `FirStream`、`fir_filter` | `signal.sosfilt`（带 `zi`） | overlap-save 分段 FFT 卷积，流式与整段结果一致 |
| `BlockCorrelator`、`correlate_valid` | `signal.fftconvolve` | 均匀分块频域卷积（UPOLS），四个模板共用一次块 FFT |
| `Resampler` | `signal.resample_poly` | 多相 FIR 重采样，支持流式分段输出 |
| `hpss_percussive`、`hpss_percussive_range` | `signal.stft`、`ndimage.median_filter`、`signal.istft` | 中值用固定比较网络按帧块计算，只算复核需要的帧 |
| `find_peaks` | `signal.find_peaks` | 支持 `height` 与 `distance` |
| `read_wav` | `io.wavfile.read` | PCM 与 IEEE float WAV，PCM 缩放到 [-1, 1] |

参考数据 `tests/fixtures/rhythm_dsp/reference.npz` 由同目录的 `make_reference.py` 生成。scipy 只在重新生成时临时装入，不进入项目依赖：

```bash
uv run --no-project --with numpy==1.26.4 --with scipy==1.13.1 python tests/fixtures/rhythm_dsp/make_reference.py
```

流式检测每 20 ms 块做一次带通、一次四模板相关和一次能量归一化。每个模板位置的 NCC 只算一次并保存，峰值判定不随块边界变化，whoosh 取扫描窗内的真实峰值。用一段 198 s 的实机录屏逐块回放，i7-13650HX 笔记本和 Ryzen 9 9950X3D 上每块平均都不到 0.5 ms，p99 不到 1 ms；一次 HPSS 复核约 10–25 ms，只在出现弱音候选时运行，在检测线程里执行，不阻塞采集线程。在 9950X3D 上，未进入挑战时回环采集约占一个核的 2%，挑战中采集加检测约 4–5%；按键等待的时间误差与关闭音频时相同。

## 谱面与回放时序

- whoosh 标记 LISTEN 小节起点，PLAY 小节从 `whoosh + bar` 开始；小节只用来切回合，不决定格子。
- 3-2-1 的三个 beep 等间隔，间隔即初始 `beat_period`，第一个 beep 为 `beat_zero`；网格按拍展开，每拍 `BEAT_SUBDIVISIONS = 4` 格。
- 倒数只有两个间隔，直接自由运行会漂移（同一首歌两场给出 699–709 ms 的估计，录音里的真实值约 705.5–706.6 ms）。因此拍长用新识别的有效 whoosh 加权融合：
  - whoosh 每 2 个小节响一次。每个新的有效 whoosh 相对上一个有效 whoosh 的间隔给出一次拍长观测；漏检时按当前拍长推断跨了几个 2 小节间隔，再均摊。
  - 观测以权重 `w` 融入当前拍长：`beat_period += w * (obs - beat_period)`。
  - 权重曲线为 `w = 0.01 + 0.29 * (1 - s^3)`，其中 `s = min(1, 小节数 / 34)`：开局 0.3，第 17 小节约 0.264，第 30 小节约 0.10，第 34 小节（约第 17 轮）降到 0.01，之后保持 0.01。
  - 每个 whoosh 只处理一次。3-2-1 只提供拍数和初始相位。
- 合成相位从第一个有效 whoosh 自身的时间起算。会话入口的 banner 帧只用来进入挑战：常驻辅助每 0.1 s 轮询一次，加上截屏和识别，banner 通常比 whoosh 晚 50–150 ms 才被识别，每场都不同。从 banner 帧起算时，这段延迟会加到整场每一次按键上（实机一场约 130 ms），所以它只写进日志。
- 每个有效 whoosh 到达时，把合成相位重锚到它预测的 LISTEN 起点。只有与拍子时钟预测的偏差不超过 `PHASE_ANCHOR_TOL = 0.3 s` 时才接受，用来拒绝 whoosh 形状的误检。漏检段在两个锚点之间按修正后的拍长自由运行。
- 每个回合的格数由 `beats = round(bar / beat_period)` 决定：4/4 和 4/2 都是 4 拍，16 格；2/4 是 8 格；3/4 是 12 格。4/2 那首只是小节更短，拍子结构不变。
- 默认 `bar = 2.181 s`；检测器拿到两个 whoosh 后，用间隔中位数反推并更新 bar。
- 每个 PLAY 开始时取 LISTEN 音符。窗口起点吸附到拍子时钟上离 `t_listen` 最近的 LISTEN 起点：`t_listen` 是会话发现切换的时间（首轮是 banner 帧，之后是相位轮询），总比真实起点晚一点，不吸附时落在第一拍上的音符会被挤出窗口。窗口长度用 whoosh 推导出的 bar，合成相位的间隔会抖动，不用来定窗口；`_refresh_beat()` 把 `beat_zero` 锚到离窗口起点最近的有效 whoosh，当前 whoosh 漏检时自然退回上一条格线，不会误用更新的 whoosh。
- 按键排程使用 whoosh 拟合出的标准 bar。`t_play - t_listen` 是合成相位的间隔，相位在小节中途重锚或轮询抖动时会变化（实测 2.75–2.88 s，真值 2.82 s）。直接拿它当 PLAY 的 bar 长度，会让整个小节的音符整体提前或延后。现在用 `bar_period`（拍子时钟推得的 bar）替换这个间隔，谱面 offset 加上 `bar_period - bar_dur` 的修正；PLAY 期间晚到的音符同样修正。
- 过滤后的音符吸附到拍子网格（`beat_zero + k * beat_period / 4`），点击使用格点时间；没有 3-2-1 的中途进场才退回 `bar / 4` 网格。吸附只消除检测抖动，不做全局时移。
- 只有带 LISTEN 音符的 whoosh 才用于建立和重锚合成相位，音乐里的 whoosh 形状误检不会凭空造出回合。锚定之后相位跟随修正后的拍子时钟，连续漏检 whoosh 不会中断会话。
- 会话结束由音频活动判定：连续 3 个小节没有检出任何音符（庆祝或回到大厅）时，`banner_phase()` 返回 `None`，再按 4.2 s 无相位超时退出。
- 单个异常的小节间隔（漏检导致 2–3 倍 bar）会被替换：音频模式用 `beat_period × 4`，视觉模式用最近几个小节的中位数。修正 `t_listen` 后再取谱面，异常值不进入 `bar_durations`。
- PLAY 开始时还没有检出音符的回合，由 `round_notes()` 找最近的 whoosh；whoosh 漏检时按上一个锚点加 bar 外推。
- 会话时钟（帧时间、相位与按键排程）使用 `time.perf_counter()`，与音频块的 `t` 是同一个时钟，`clock_offset` 恒为 0。Windows 上 Python 3.12 的 `time.monotonic()` 每 15.6 ms 才走一格，按键时间会随之抖动。
- 谱面 offset 相对 `t_listen` 计算，排程时加在 `t_play` 上，再加 `bar_period - bar_dur` 的修正，两次轮询的时机正好抵消：按键时间等于 `note.t + bar_period + AUDIO_REPLAY_BIAS`，即示范音之后一个标准 bar 再加 bias，与 banner 识别延迟和相位轮询都无关。音符时间按音频块的 `t` 换算，同一段连续音频内的时间差精确到采样。
- 从 LISTEN banner 进场时，详细日志记一次 banner 比首个 whoosh 晚多少；每轮记一次按键实际按下时间相对计划时间的平均与最晚偏差，以及发键耗时，用来核对按键是否按计划落下。
- 按键落点由 replay bias 决定：视觉为 `DEFAULT_REPLAY_BIAS = -0.055 s`，音频为 `AUDIO_REPLAY_BIAS = -0.13 s`。游戏的声音到达进程回环比对应的画面晚约 0.1 s：实机录制里，横幅比 whoosh、主持人的动作比它的音、屏幕下方的按键图标亮起比玩家的 PERFECT 音，都早约 0.1 s。旧值 -0.0175 s（视觉 bias 加姿态分类器约 37.5 ms 的滞后）假设采到的声音就在拍上，结果按键比主持人的拍晚约 113 ms：PERFECT 音比主持人的音晚 103–120 ms，按键图标亮起比主持人起手晚约 112 ms，两种测法一致。新值补上这段输出延迟和按键输入延迟。
- PLAY 期间新检出的音符按 offset 插入待点击列表，插入位置不会早于已经点击的游标。

## 开关与降级

常驻辅助页的「自动节奏挑战」卡片里有「音频识别」开关：

- 默认开启。它是 `tasks/Exploration.json` 的全局选项 `AssistRhythmAudio`，与自动拾取的触发方式一样，也能在设置页的「自动节奏挑战」分组里修改。
- 它不计入「至少开启一个辅助功能」的判断，只开这一项不会启动空任务。
- 关闭后不启动音频采集，节奏挑战走原有的视觉识别。

任务侧由 `AssistRhythmAudio` 的 `Yes` / `No` 写入 `MaaPetit_Assist_Rhythm_Audio` 的 `custom_action_param.value`。该节点在 `resource/pipeline/exploration.json` 中默认为 `true`，agent 用 `_feature_enabled("MaaPetit_Assist_Rhythm_Audio", True)` 读取。

降级顺序：

1. 采集初始化失败或打不开音频来源：记录日志，本次常驻辅助的节奏挑战都使用视觉识别。
2. 某一场开始时音频会话启动失败：这一场使用视觉识别，下一场再尝试音频。采集中途中断（例如设备被移除）时，检测线程停止，这一场在静默超时后结束，之后每一场都使用视觉识别，日志写明原因。
3. 某一轮没有检出音符：这一轮没有谱面，不切回视觉；PLAY 期间继续等待晚到的音符。

## 关键参数

| 参数 | 取值 | 位置 | 说明 |
| --- | --- | --- | --- |
| `SR` | 48000 | `rhythm_audio.py` | 检测采样率 |
| `BAND` | 300-6000 Hz | `rhythm_audio.py` | 检测带通 |
| `HOP` | 960 采样（20 ms） | `rhythm_audio.py` | 流式块长 |
| `DEFAULT_BAR` | 2.181 s | `rhythm_audio.py` | 首轮小节时长，之后按 whoosh 间隔更新 |
| `BEAT_SUBDIVISIONS` | 4 | `rhythm_audio.py` | 每拍格数；4/4 与 4/2 每小节 16 格 |
| `COUNTDOWN_MIN_GAP` / `COUNTDOWN_MAX_GAP` | 0.30 / 1.00 s | `rhythm_audio.py` | 3-2-1 beep 间隔范围，覆盖不同曲速 |
| `GRID_PHASE_SEC` | 0.0 s | `rhythm_audio.py` | 没有 3-2-1 时 bar 网格的相位校准 |
| `WHOOSH_MIN_GAP` | 3.0 s | `rhythm_audio.py` | 两个 whoosh 的最小间隔 |
| `HPSS_WIN` / `VERIFY_DELAY` | 2.0 / 0.30 s | `rhythm_audio.py` | HPSS 复核窗口长度与等待时间 |
| `PREROLL_SEC` | 2.6 s | `rhythm_audio_runtime.py` | 会话开始时回放的历史长度 |
| `COUNTDOWN_WINDOW_SEC` | 6.0 s | `rhythm_audio_runtime.py` | 会话开始时搜索 3-2-1 的历史长度；采集默认保留 6 s 历史 |
| `PHASE_END_SILENCE_BARS` | 3.0 | `rhythm_audio_runtime.py` | 连续多少个小节没有音符才判定会话结束 |
| `WHOOSH_TEMPO_MIN_GAP` / `WHOOSH_TEMPO_MAX_GAP` | 3.0 / 6.5 s | `rhythm_audio_runtime.py` | 有效 whoosh 间隔的基本范围；漏检时按推断的 2 小节间隔数放宽上限 |
| `PHASE_ANCHOR_TOL` | 0.3 s | `rhythm_audio_runtime.py` | 有效 whoosh 重锚合成相位时允许的预测偏差 |
| `TEMPO_WEIGHT_START` / `TEMPO_WEIGHT_MIN` | 0.3 / 0.01 | `rhythm_audio_runtime.py` | 新 whoosh 观测影响拍长的起始与最小权重 |
| `TEMPO_WEIGHT_DECAY_BARS` | 34.0 | `rhythm_audio_runtime.py` | 权重从 0.3 衰减到 0.01 所跨的小节数（约 17 轮） |
| `DEFAULT_REPLAY_BIAS` | -0.055 s | `rhythm_vision.py` | 视觉链路按键提前量 |
| `AUDIO_REPLAY_BIAS` | -0.13 s | `rhythm_vision.py` | 音频链路按键提前量（游戏音频输出延迟加按键输入，实测） |

## 调试 UI

`tests/rhythm_audio_debug/` 用一段录屏核对预编码谱库：把 `charts.json` 里的谱面对齐到录屏，逐轮显示每个音选了哪个键、检测器听到了什么，并可以直接在时间轴上修改谱面。每张谱固定节奏和每轮的同键关系（`pattern` 里同一字母的音按同一个键），按键每轮随机，所以每轮只需要判断 X/Y/Z 各是 A/W/D 中的哪个。

在仓库根目录执行；不带参数也能启动，视频区就是「点击选择录屏」按钮：

```bash
uv run python -m tests.rhythm_audio_debug --video "path/to/recording.mp4" --charts "path/to/charts.json"
```

本机没有 ffmpeg 时，用 `uv run --with imageio-ffmpeg` 临时带上 `imageio-ffmpeg`。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--video` | 无 | 启动即加载该录屏；录屏没有音轨时自动用同目录同名的 `.m4a` 等音频 |
| `--audio` | 自动 | 指定音频：WAV 直接用，其它格式经 ffmpeg 转换 |
| `--charts` | 自动查找 | 谱库；依次找 `resource/audio/rhythm/charts.json`，以及仓库和上三级目录里的 `.build/rhythm-charts/charts.json` |
| `--ffmpeg` | 自动查找 | 显式指定 ffmpeg，查找顺序为 PATH、`imageio-ffmpeg`、`3rd/` 便携版 |
| `--bar` | 自动 | 强制检测器的小节时长 |
| `--start` | 第一轮前 0.5 s | 加载后跳到的秒数 |
| `--check` | 关闭 | 只打印谱面识别、逐轮选键和待核对清单，不开窗口，必须配合 `--video` |
| `--snapshot` | 无 | 加载后把窗口截成 PNG 并退出，游戏画面模糊处理 |

首次加载会在视频同目录生成 `<视频名>_rhythm_debug/`，包含 48 kHz 单声道 WAV 和 960 宽 @30 fps 的预览代理。

![调试 UI 截图](../../images/rhythm-audio/debug-ui.png)

*一段实机录屏里「星空漫游指北·困难」的 R08（同键 XYZZ），选中第 6 位的音；游戏画面已模糊。*

识别与选键分四步：

1. 检测器对整段音频算出 A/W/D 的模板匹配曲线（`key_curves`）和 whoosh 曲线，再挑出音符，与运行时是同一套模板和参数。
2. 每张谱的音符、LISTEN 窗口和回合起点在 5 ms 网格上与检出做互相关，取得分最高、互不重叠的谱面；命中至少 max(6, 期望音数的一半) 且 F1 ≥ 0.5 才接受。谱面选择框也可以手动指定一张谱。
3. 用命中的音符和 whoosh 峰做最小二乘，拟合起点和小节长度，残差超过 25 ms 的点不参与。
4. 每个音在格点附近 ±0.35 个十六分内取各键曲线的最大值，枚举 X/Y/Z 到 A/W/D 的所有一一对应，取总分最高者；「余量」是最佳与次佳分配的分差。

时间轴有三行：

- 谱面：颜色是本轮选中的键（红 A、绿 W、蓝 D）。实心表示检出且同键，黄角表示检测器听到的是别的键，浅色表示没检出但该键得分不低于 0.40，空心表示没有证据；橙色虚框加「?」、「½」、「•」分别表示待核对、半格和未保存的修改；PLAY 段的虚线框是玩家要按的位置。
- 检出：检测器挑出的音符，底部带黄脚的不在谱上。
- 证据：A/W/D 三条匹配曲线和灰色的 whoosh 曲线。

右侧「待核对清单」按时间列出需要人工确认的位置，N/P 逐项跳转：

| 类型 | 含义 |
| --- | --- |
| 待核对 | 谱上标记了 `unsure` 的音 |
| 半拍 | 落在半格（三十二分）上的音 |
| 听不到 | 没有检出，三个键的得分都低于 0.30 |
| 方向 | 检测器听到的键和按同键关系选出的键不同 |
| 多出 | LISTEN 窗口里有得分不低于 0.50 的检出不在谱上 |
| 分配 | 本轮余量低于 0.15 |

播放跟随声卡的播放位置，可以在 0.5× 到 2× 之间变速（音调跟着升降）、循环当前回合，也可以在谱面音符和玩家应按的位置叠加 A/W/D 三种音高的提示音。打开「编辑谱面」（E）后可以加音、改组、标记待核对和删除，改动立即重算本轮选键；Ctrl+S 保存时，第一次把原文件留作 `charts.json.bak`，之后整文件原子替换。谱库格式、完整的界面说明和快捷键见 `tests/rhythm_audio_debug/README.md`。

## 测试与验证

```bash
uv run --frozen pytest tests/test_rhythm_dsp.py tests/test_rhythm_audio.py tests/test_rhythm_audio_runtime.py tests/test_rhythm_vision.py
```

- `test_rhythm_dsp.py`：`rhythm_dsp.py` 与 scipy 参考数据逐项比对，包括流式与整段一致、HPSS 中值网络与 `np.median` 一致、各种 WAV 格式。
- `test_rhythm_audio.py`：模板、HPSS、NCC、整段匹配曲线（`key_curves`）的峰位与复用、流式检测的确定性与重置、回合字符串、曲目切分、3-2-1 拍子时钟与动态格数。
- `test_rhythm_audio_runtime.py`：在假采集上验证读游标的预卷与跟读、结束会话与采集中断时检测线程退出、丢失音频补静音、3-2-1 时间轴、谱面窗口与最近 whoosh 锚点、谱面窗口吸附到 LISTEN 起点、拍子重锚与 0.3 s 容差、whoosh 加权拍长、无截屏的相位时钟及其从首个有效 whoosh 起算。
- `test_rhythm_vision.py`：视觉解析与调度、音频谱面与晚到音符补入、音频独占模式、异常小节替换、相位时钟中断后退出、标准 bar 按键排程、banner 延迟与每轮按键偏差日志，以及音频不可用时整场改用视觉。

离线验证使用一局困难曲的实机录屏（13 个回合）：谱面 13/13 回合、47 个音符与手工核对表逐格一致。

预编码谱面取自 8 首曲子各 3 个难度的参考录屏。在这 24 段录屏上，调试 UI 不看文件名也能 24/24 认出谱面，逐轮选出的按键与提取谱面时记录的一致（1153 个音）。另一段包含简单、困难两局的实机录屏，26 轮选键与手工核对表全部一致。

## 限制与排障

- 优先只录游戏进程的声音。系统不支持进程回环（早于 build 20348）或拿不到游戏进程时，改录默认播放设备的全部声音：这时游戏要从默认播放设备输出，其他程序的声音也会录进来。游戏被静音时检不出音符。
- `AUDIO_REPLAY_BIAS` 是在一台机器上、一局简单歌里实测的。进程回环的时间戳比整机回环晚 9–19 ms，每条流不同，按键输入延迟也随帧率变化，换一台机器可能偏约 ±10 ms。每局用「按键到玩家 PERFECT 音」的往返时间自校准可以消除这部分，目前还没做。
- A 的 -136.3 ms 是在当前音效和一首困难曲上校准的；游戏更换音效后需要重新生成模板并复核该偏移。
- 模板来自当前游戏版本。版本更新更换音效后，按 `resource/audio/rhythm/README.md` 的说明重建。
- 3-2-1 必须落在采集历史（6 s）内；中途进场没有倒数时退回 `bar / 4` 网格，精度会下降。
- 4/2 那首只是小节更短，`beats = round(bar / beat_period)` 会自然得到更少的拍，不需要单独的拍号表。
- 暂不支持 6/8：它的拍是附点四分，每拍 3 格，需要 `BEAT_SUBDIVISIONS = 3` 和不同的拍相位。
- 进入挑战仍需要一次视觉 banner；进入后不截屏，LISTEN/PLAY 和结束都由 whoosh 与拍子时钟驱动，结束后主循环继续其他辅助。
- 日志出现「音频采集不可用」或「使用视觉识别」时，先看日志里的原因，再检查游戏是否静音、「音频识别」开关是否开启；录的是默认播放设备时，还要检查游戏是否从默认播放设备输出。

## 源码索引

- `src/maapetit/agent/rhythm_dsp.py`：`BlockCorrelator`、`FirStream`、`Resampler`、`hpss_percussive_range`。
- `src/maapetit/agent/rhythm_audio.py`：`RhythmAudioDetector`、`analyze`、`key_curves`、`notes_from_curves`、`build_rounds`。
- `src/maapetit/agent/rhythm_audio_runtime.py`：`RhythmAudioRuntime`。
- `src/maapetit/agent/rhythm_vision.py`：`run_rhythm_session`、`RhythmAudioSource`、`sanitize_bar_duration`、`parse_listen_notes`。
- `src/maapetit/agent/daily/exploration.py`：`_open_rhythm_audio`、`_feature_enabled("MaaPetit_Assist_Rhythm_Audio", True)`。
- `tasks/Exploration.json`：`AssistRhythmAudio` 选项与 `rhythm_assist` 设置分组。
- `tests/rhythm_audio_debug/charts.py`：谱库读写、谱面识别与对齐、逐轮选键、待核对规则。
- `tests/rhythm_audio_debug/README.md`：调试 UI 的详细说明。
