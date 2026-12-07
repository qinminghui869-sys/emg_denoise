# 架构与算法

使用入口见 [README](../README.md)。本文只记录数据流、算法边界和模块职责。

## 包布局

```text
emg_denoise/
  dsp/         filters / offline / RealtimeDenoiser
  pipeline/    retime / replay / batch / timebase / meta
  qc/          只读质量检查
  io.py        边界 I/O
  cli.py       命令行
```

`viz/` 是离线波形浏览器，不在 Python 包内。

## 数据流

```text
采集 parquet / CSV（tick 量化时间戳 + 通道）
    → pipeline.retime
    → 分段重建的时间轴；诊断写入 meta/info.json
    → 可选 .timebase.json
```

```text
时间戳递增的 parquet / CSV
    → pipeline.replay
        默认 dsp.offline
        --causal 时 RealtimeDenoiser
    → <stem>.denoised.*
    → features.<key>.denoised 与 episodes_stats
    → 可选 *.report.json 与 *.mask.parquet
```

信号列是 `timestamp`、通道和原有元数据。`valid` / `segment_id` 不进入信号文件，避免被 LeRobot 读取器当成额外通道。

## 时基

默认 `anchor_interpolation`。约两个 tick 的跳变（容差 ±0.05 tick）是校正点，更大的缺口不是。相邻校正点 `(a, t_a)`、`(b, t_b)` 之间：

```text
t_i = t_a + (i - a) * (t_b - t_a) / (b - a)
```

间距可以是 9、18 或其他样本数。校正点本身、第一个校正点之前和最后一个校正点之后保持原时间戳。不足两个校正点时整个文件不变。局部周期偏离标称超过 20%，或区间内有超过三个标称周期的间隔时，该区间保持原样并告警。样本值逐位不变，也不降采样。

`uniform` 是显式旧模式。`stitch` 和 `non_negative` 只对旧模式有效。

## 去噪

固定链路，不去直流。超过三个标称周期的间隔处分段。段内时间戳不均匀时，先线性映到内部均匀网格，滤波后再映回；保存的时间戳和样本数不变，段数记为 `resampled_segments`。短于 32 点的分段保留原信号，计入 `unfiltered_samples` 并标记 invalid。

| 顺序 | 作用 |
|---|---|
| 镜像延拓 | 整段偶对称反射后滤波，再裁回原长度 |
| 20 Hz 二阶 Butterworth 高通 | 衰减低频漂移。通带最大平坦 |
| 450 Hz 四阶 Butterworth 低通 | 衰减带外高频。不能消除已经发生的混叠 |
| `filtfilt` | 正向再反向。内部区间零相位；幅频响应是单向的平方，截止和陷波更深、更宽 |
| 周期对齐 | 把不像工频周期的端部改写成内侧周期。会改写边界样本 |
| 周期延拓 | 按 50 Hz 重复首尾，给梳状提供边界。取决于这些片段是否代表周期干扰 |
| 50 Hz 梳状，带宽 2 Hz | 抑制 50 Hz 及其整数倍。单向 Q = 25。双向后陷波更宽，也会削弱同频肌电 |
| 端点消振 | 端部能量明显高于内部并逐渐衰减时，向内部反射交叉淡化。可能同时衰减真实激活 |

`--causal` / `RealtimeDenoiser` 使用同一截止的因果滤波，要求均匀时基，不做镜像、`filtfilt`、周期对齐、周期延拓和端点消振。

因果接口：

| 规则 | 行为 |
|---|---|
| 采样 | 2000 Hz，可用 `sample_rate_hz` / `--rate` 覆盖，仍须接近 2 kHz。单次调用不可跨缺样区 |
| 分块 | 建议 20 点。更长输入在内部按块切开 |
| 断流 | 向前跳变重置状态并开新分段。倒退或重复时间拒绝 |
| 预热 | 启动或 `reset()` 后的前 1 秒标记 `valid=False`，滤波继续 |
| 无效输入 | 更新状态之前拒绝，避免 NaN 进入滤波器 |

离线路径没有这段预热。波形时间戳是采样时刻，不是处理完成时间。输入输出使用同一单位。`modality` 在一次会话内只读。

## 模块职责

| 模块 | 负责 | 不负责 |
|---|---|---|
| `dsp.filters` | 固定 EMG DSP、梳状、输入矩阵校验 | 采集、文件读写 |
| `dsp.offline` | 文件离线 filtfilt | 流式状态 |
| `dsp.core` | 因果处理、原时间戳、预热与断流 | 命令行、设备驱动 |
| `pipeline.timebase` | tick 估计、校正点、分段时间轴 | 读写文件、改样本值 |
| `pipeline.retime` | 阶段一文件读写 | 滤波、重采样 |
| `pipeline.replay` | 阶段二文件去噪 | 参数界面 |
| `pipeline.batch` | glob、镜像或就地编排 | 单文件算法 |
| `pipeline.meta` | 合并诊断、sidecar 回填 | DSP |
| `qc` | 发现、窗口指标、报告 | 修改信号、时基或 meta |
| `io` / `cli` | 校验、原子写入、摘要或 JSON | 选择滤波系数 |
| `viz/` | parquet、JSON/CSV、采集 npz | 写回去噪文件、设备驱动 |

批量输出按输入相对公共父目录镜像，避免同名文件覆盖。输出 CSV 和单个 JSON 各自原子替换。输入、输出和报告路径不得冲突，含符号链接和硬链接别名。

## 浏览页

`viz/viewer.html` 的 EMG 手动链路与 `eed process` 相同。去直流只减去显示和频谱中的通道均值。「去直流」不代替 20 Hz 高通，也不写入去噪文件。陷波的 filtfilt、周期延拓、周期对齐和端点消振默认关闭。实验自适应 FIR 只在页面预览。

`viz/npz_loader.js` 读取 `emg_data` 与 `emg_timestamps`。文件名含 `right` / `left` 时分别当作右手和左手。没有时间戳时按 2000 Hz 的样本序号排列。IMU 不进入波形。

## EMG QC

`qc/` 只读。`discovery.py` 发现并读取数据，保留异常值。`signal.py` 计算窗口和频谱。`report.py` 写终端输出和原子 JSON/CSV。QC 不调用 retime 或 denoise，也不更新 meta。

窗口不跨非有限值、时间倒退或疑似缺口。因果对照要求 `causal_stream` 记录，以及与 timestamp 对齐的布尔 valid mask。没有处理记录时不假定为离线。现存 `.bak` 不保证是首次采集原件。

`--rate` 覆盖 feature.fps，否则默认 2000 Hz。`--window-s` 和 `--step-s` 调整窗口，默认 2 秒窗、1 秒步。`--config` 只能覆盖下列键，未知键报错：

```json
{
  "rate_warn_fraction": 0.01,
  "rate_error_fraction": 0.05,
  "gap_periods": 3.0,
  "uniform_tolerance_s": 0.000001,
  "flatline_s": 1.0,
  "rms_mad_multiplier": 8.0,
  "line_fraction_warn": 0.20,
  "adc_min": null,
  "adc_max": null,
  "clipping_fraction_warn": 0.01
}
```

这些门限是初始工程策略，需要人工标注校准。`adc_min` 和 `adc_max` 必须同时给出，单位与输入一致；缺省时不判断削顶。

工频指标是 20–450 Hz 内各 50 Hz 谐波 ±2 Hz 的能量占比。窗内 Welch 使用最长 1 秒的子段。低频是 <20 Hz，高频是 >450 Hz。不可用频带、零功率和短片段写 null。原始量化时间轴按标称采样率估算频谱，不插值。间隙只标为疑似断流，不估计丢样数。谱变化不代表真实 SNR 或肌电保真度。
