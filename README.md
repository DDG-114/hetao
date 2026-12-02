# 国网光伏功率预测 12 卡实验

GEFCom2014 光伏与 Stanford SKIPP’D 的方法、数据和火花奖评分时域见公开数据回测手册。Stanford 的逐月表保留数据论文的 30.1 kW-DC 额定容量与模型训练时的 30.0 kW 两种口径。两套数据均可按月查看与门槛的差距。[回测手册](docs/OPEN_BENCHMARKS.md) · [逐月精度图](docs/results/光伏月度精度.png) · [Stanford 逐月成绩](docs/results/Stanford按额定容量逐月.csv) · [GEFCom 原赛逐站逐月成绩](docs/results/GEFCom原赛逐站逐月.csv)

面向第 4 小时与 D+1 的精度优化。默认队列包含 **13 类模型、9,050 个唯一训练配置**。12 张卡各跑独立任务，第一批覆盖 6 个较大模型和两个主要时域，后续做输入、损失、残差基准、历史长度、容量裁剪、模型规模和分站消融。

| 任务 | 输出 | 月度评分窗口 |
|---|---|---|
| 15 分钟 | 1 点 | 全部 1 点，MAE 和 RMSE |
| 4 小时 | 16 点 | 第 13–16 点 |
| 短期 | 次日零点起 72 小时，共 288 点 | D+1 的第 1–96 点 |

参考线用 `1 − RMSE/Cap`，15 分钟另报 `1 − MAE/Cap`。先计算每站每月，再对月和站点等权平均。模型按验证集冻结选定，测试由单独命令运行。具体协议和分设备利用率读法见 [运行手册](docs/RUNBOOK.md)，优化方向和论文见 [方法清单](docs/METHODS.md)。

## 单机 12 张 H100

在 H100 节点启用 Python 3.11–3.13 的环境，使用节点已验证的 CUDA 版 PyTorch 2.5 或更新版本。建立新环境时可按驱动选择 [PyTorch 官方 CUDA 安装方式](https://pytorch.org/get-started/locally/)。国网 ZIP 使用交接方已有的数据包，或者提供包含 `data_original/solar_stations` 和 `data_final` 的已解压目录。

```bash
git clone https://github.com/DDG-114/hetao.git
cd hetao
python -m pip install -r requirements.txt
PV_SOURCE=/absolute/path/to/national.zip
PV_RUN=runs/h100_20261202_noon
PV_UNTIL=2026-12-02T12:00:00+08:00

python -m pv_sweep check-gpus --workers 12
python -m pv_sweep prepare --source "$PV_SOURCE" --cache data/national.npz
python -m pv_sweep plan --preset h100 --output "$PV_RUN/plan.json"
nohup python -u -m pv_sweep launch --workers 12 \
  --dataset data/national.npz --run "$PV_RUN" --plan "$PV_RUN/plan.json" \
  --until "$PV_UNTIL" > "$PV_RUN/controller.log" 2>&1 &
```

上述截止时间是 **北京时间 2026 年 12 月 2 日 12:00**。默认在截止前预留 45 秒写断点。后续复跑时把 `--until` 改成相应带时区的绝对时间。专用节点可以用 `--devices` 以逗号分隔指定 12 个 GPU UUID。先看控制器与 worker 日志，同时查看每张卡的时间序列。

```bash
tail -f "$PV_RUN/controller.log" "$PV_RUN/worker-00.log"
python -m pv_sweep telemetry --run "$PV_RUN"
```

## Slurm 多机 12 卡

整个作业使用同一份共享仓库、数据缓存和计划。以下为 3 台节点各 4 张卡的例子。队列提交参数以集群实际的 GPU 类型和分区命名为准。

```bash
sbatch --nodes=3 --ntasks=12 --ntasks-per-node=4 --cpus-per-task=4 \
  --gpus-per-node=h100:4 --time=13:00:00 --signal=USR1@120 \
  scripts/slurm.sh "$PWD/data/national.npz" "$PWD/$PV_RUN" \
  "$PWD/$PV_RUN/plan.json" "$PV_UNTIL"
```

## 截止后整理

```bash
python -m pv_sweep select --run "$PV_RUN"
python -m pv_sweep evaluate --dataset data/national.npz --run "$PV_RUN" \
  --device cuda:0 --export-predictions
python -m pv_sweep telemetry --run "$PV_RUN" > "$PV_RUN/gpu_report.json"
```

主要结果为 `validation_leaderboard.csv`、`selected.json`、`test_report.json` 和 `forecasts-*.csv.gz`。预测文件包含发报时点、历史截止时点、目标时点、提前步数、预测 MW、可用实测 MW 和评分窗口标记。选模前可以用 `python -m pv_sweep baseline --dataset data/national.npz --split val` 记录同窗历史基线。
