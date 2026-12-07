# emg-denoise

[![CI](https://github.com/qinminghui869-sys/emg_denoise/actions/workflows/ci.yml/badge.svg)](https://github.com/qinminghui869-sys/emg_denoise/actions/workflows/ci.yml)

约 2000 Hz 腕部 EMG 的时基重建、离线去噪、只读质检和浏览器对照。版本 0.3.0。命令是 `emg-denoise`，短别名 `eed`。

文件去噪默认零相位。`RealtimeDenoiser` 和 `eed process --causal` 是因果流式；本机回放不能当作端到端延迟。仓库不含采集驱动。文件名含 `eeg` 的记录会被拒绝。

[架构与算法](docs/architecture.md) · [链路图](dag.html) · [贡献](CONTRIBUTING.md) · [变更](CHANGELOG.md)

## 安装

需要 Python 3.10–3.13。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
eed --help
```

找不到命令时用 `.venv/bin/eed`。

## 命令

诊断默认写入会话 `meta/info.json`。`--json` 打印完整结果，`--sidecar` 另写旁路文件，`--no-update-meta` 不改 meta。

```bash
# 只改时间戳。--inplace 时原件改为 *.bak
eed retime observation.left_wrist_emg.parquet --output retimed.parquet

# 去噪，默认写出同目录 <stem>.denoised.parquet
eed process observation.left_wrist_emg.parquet
eed process observation.left_wrist_emg.parquet --causal

# 就地重建并去噪。已有 .bak 时再次 --inplace 需要 --force
eed batch '/path/to/**/observation.*_wrist_emg.parquet' --inplace --denoise

# 不改原数据
eed batch '/path/to/**/observation.*_wrist_emg.parquet' --output-dir out/ --denoise

# 只读质检
eed qc /path/to/session --output-dir artifacts/emg-qc
eed qc /path/to/session --require-denoised --strict

# 把旧 sidecar 写回 meta。保留旁路文件时加 --keep-sidecars
eed meta-backfill /path/to/session
```

| 产物 | 内容 |
|---|---|
| `*.parquet`（`--inplace` 之后） | 重建后的时间轴，样本值不变 |
| `*.parquet.bak` | 重建前的原件 |
| `*.denoised.parquet` | 去噪波形：`timestamp`、通道和原有元数据，不含 `valid` / `segment_id` |
| `meta/info.json` | `timebase` 与 `*.denoised` feature |
| `episodes_stats.jsonl` | 派生特征的 min / max / mean / std / count |
| `*.mask.parquet` | 仅 `--sidecar`：逐样本 `valid` / `segment_id` |

采样率优先 `--rate`，否则读 `meta/info.json` 的 `fps`，再否则由时间戳估计。

时基默认在相邻校正点之间均分，首尾和异常区间保持原时间戳。去噪默认顺序是镜像、双向 20 Hz 高通、双向 450 Hz 低通、周期对齐、周期延拓、双向 50 Hz 梳状、端点消振。分段、边界和因果路径见[架构说明](docs/architecture.md)。

一次单进程测量中，重建加去噪约 370 小时数据 / 小时墙钟，峰值内存约 0.15 GiB（i7-14700KF）。这不是延迟承诺。

## 可视化

```bash
python3 -m http.server 8765 --directory viz
```

打开 <http://127.0.0.1:8765/>，页面会进入查看器，并且不预载示例。

| 入口 | 读取 |
|---|---|
| 打开文件夹 | 左右腕 EMG parquet；没有 parquet 时读目录中的 `.npz` |
| 打开 Parquet | 一个或多个腕部 EMG，包括 `*.denoised.parquet` |
| 打开 NPZ | `emg_data` 与 `emg_timestamps`。文件名含 `left` / `right` 区分左右手。IMU 不显示 |
| JSON/CSV | 示例 JSON，或带 `timestamp` 列的 CSV |
| 加载示例 | `viz/data/sample_emg.json` |

页面上的 EMG 手动链路与 `eed process` 相同。「去直流」只影响显示和频谱。实验 FIR 只在页面里预览。

## 质检

`eed qc` 不修改信号、时间轴或 meta。目录扫描只发现文件名含 `emg` 的信号，并跳过派生文件和 mask。显式给出的文件名不要求含 `emg`。

`--output-dir` 写入 `summary.json`、`channels.csv` 和 `findings.csv`。退出码 `0` 表示无错误，`1` 表示有错误或 `--strict` 下的告警，`2` 表示参数或执行失败。缺备份或处理记录时标为未验证。门限和频谱定义见[架构说明](docs/architecture.md#emg-qc)。

## 开发

```bash
make check
```

严格类型检查使用 Python 3.12。覆盖率门槛 85%，含分支。约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。

本仓库未附带许可证。提交前确认你有权提供相应代码。
