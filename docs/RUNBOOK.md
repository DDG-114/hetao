# 运行手册

## 交接清单

- 运行端需要项目仓库、国网 8 个光伏站的原始 XLSX 和最终 CSV，以及 CUDA 版 PyTorch。ZIP 可以直接交给 `prepare`。已解压目录可用 `--source /path/to/national`。
- 连通多机共享目录时，把计划、缓存与运行目录放在支持文件锁和原子重命名的共享文件系统。运行命令应从仓库根目录执行。
- 核对节点实际可见的是 12 张完整 H100。单机启动器按 GPU UUID 绑卡。Slurm 入口要求每个任务只有一张可见卡，并读取 `SLURM_PROCID` 分配实验。
- 推荐预留足够的共享存储给模型和日志。默认每个 worker、任务与站点范围保留最好的两个已完成权重，并保留活跃任务断点。长夜运行宜预留数十 GiB，实际随参数量和完成场次变化。

## 时间约定与数据质量

1. `prepare` 把时间戳规整到北京时间的 15 分钟网格。默认用原始表标记功率真值，历史气象向前填充。只有位于预测截止之前的数据进入历史特征。训练期按站拟合季节均值和出力上包络。
2. 有原始表时，评分窗口必须含真实实测功率。训练的其他预报点按其是否有实测值做损失掩码。历史功率窗口缺观测时暂不进入基准实验，覆盖窗口数在报告里留痕。只有清洗表时可用 `--allow-cleaned` 做诊断，缓存会记录原始表是否可用。
3. 默认 `--split common` 取站点共同历时的 60% 和 70% 作为共同界线，保留较长站点之后的测试数据。这样共享模型的训练时段早于所有站点的测试。若要复查项目 PPT 原先的逐站 6∶1∶3 比例，另生成 `--split site` 缓存，报告里标明切分方式。
4. `plan --issue-lag Q` 表示 D+1 历史截止比目标日零点提前 Q 个 15 分钟，截止时刻本身不进入输入。默认 Q=0，前一日 23:45 为最后可用观测。若发报规定更早，按实际截止设 Q 并重建计划。
5. 日前验证与测试在零点启动 288 点输出，验收选模看前 96 点。训练队列含滚动窗口、仅零点窗口及步长消融。每个分区的完整预测标签区间都限制在该分区内。
6. 首轮筛选只用验证集。运行结束后用 `select` 冻结验证优胜权重，再用 `evaluate` 读测试。修改模型、截止口径或切分后的新评估应单独建运行目录。

## GPU 读数

每张卡独立训练，通过 BF16 autocast、支持 Tensor Core 的矩阵计算、GPU 常驻时序数组和向量化窗口索引减少等待。每个配置用真实训练样本做微批探测，并为 AdamW 状态留出空间。默认 PyTorch 分配预算是设备显存的 90%。`--memory-target` 设置上限，`max_batch` 设置候选大小。

`telemetry*.csv` 记下物理 UUID、利用率、显存、功耗、配置功率上限、温度以及 UTC 采样时间。汇总报告分别给出平均利用率、利用率达到 90% 的采样占比、功率平均与峰值、功耗占功率上限的比例和显存峰值。H100 具体形态和节点配置影响功率上限，判断时使用卡自身上报的上限。[NVIDIA H100 规格](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306?download=1) · [nvidia-smi 字段文档](https://docs.nvidia.com/deploy/nvidia-smi/index.html)

实卡开始训练后用 5–10 分钟的滚动记录检查 12 个 UUID 是否均在推进，并从 `worker-XX.log` 核对 `batch_probe`、epoch 与显存回退。功耗和有效显存由实际测量验收。若早期并发探测影响显存，先看日志确定是参数量、激活、优化器状态或节点上的其他上下文占用。可通过 `plan --batch-ceiling N` 生成新计划以调整批上限，或将大窗口、深层 patch/TCN 计划与小基线分别运行。长历史和较大模型仍要以验证效果评估。

PyTorch 的 SDPA 会按设备和输入选择实现。BF16、融合优化器和向量化窗口是默认路径。若后续测试编译或静态形状优化，应从稳定批次单独对比吞吐，计入编译时间。[PyTorch 性能指南](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) · [SDPA 官方文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

## 截止与恢复

- 每个 worker 每批检查绝对截止时间，按设定提前进入断点收尾。周期断点含训练状态、优化器状态、epoch 与批偏移、随机状态。
- 同一个运行目录绑定缓存和计划的 SHA-256、worker 总数和样本限制。用相同命令和新的 `--until` 恢复时，已完成任务跳过，未完成任务从可用断点继续。
- 单个试验出现显存不足会尝试缩小批上限。失败路径记录 `error.log` 和状态，其它候选继续执行。
- 多机作业必须在目标截止之前拿到资源。队列等待、外部抢占和节点限制由 Slurm 作业记录核对。[Slurm srun](https://slurm.schedmd.com/srun.html) · [Slurm sbatch](https://slurm.schedmd.com/sbatch.html)

## 核查输出

- `current.json` 和 `progress.json` 记录任务和训练进度。
- `summary.json` 记录配置、选模轮次、实际批大小以及逐站逐月验证结果。
- `validation_leaderboard.csv` 单列共享训练和逐站训练的排名。
- `selected.json` 冻结入选配置。
- `test_report.json` 给出测试的月度准确率、样本量和站点分数。
- `forecasts-*.csv.gz` 带完整提前期，便于逐点复算 4 小时的最后四点和 72 小时的 D+1。
