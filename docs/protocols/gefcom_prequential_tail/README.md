# GEFCom 逐期签发的大幅误差校准

以已冻结的堪培拉滚动电表订正预测为基线。每折使用该基线在早期已经发出的历史预测及随后取得的原始电表，拟合大幅高估、普通误差和大幅低估的概率及条件幅度。历史起报日按 55%、20%、25% 划分训练、概率校准和选模，每段标签须在下一段起报前完成，全部历史标签离首次正式起报至少 36 小时。CFS 采用 12 小时缓冲，JMA 核对原件入库时刻，堪培拉机场天气采用 60 或 180 分钟。延迟回放同时沿用基线的 60 分钟电表记录延迟。[时间规则和模型参数](registration.json)

训练候选包括直接修正、原始概率修正、校准概率修正及两个一半权重的组合。独立选模段较基线提高至少 0.025 个百分点并达到白天样本要求才采用候选。天气输入缺失、夜间或训练支持不足时沿用原预测。评分保留原赛 15 个月三种产品、原电表缺测掩码和起报时刻。

| 评分项 | 主回放准确率 | 较已冻结基线 | 延迟回放准确率 | 延迟回放较对应基线 |
| --- | ---: | ---: | ---: | ---: |
| UTC 第 4 小时 | 92.1103% | −0.0058 个百分点 | 92.1012% | −0.0081 个百分点 |
| UTC 日前 | 91.7127% | +0.0056 个百分点 | 91.7075% | +0.0055 个百分点 |
| 悉尼当地日前 | 91.5772% | +0.0677 个百分点 | 91.5646% | +0.0494 个百分点 |

悉尼主回放相对现有基线变化的 95% 三个月区块区间为 +0.0137 至 +0.1178 个百分点。悉尼白天的大幅误差观察发生率为 6.16%，预测均值从 4.76% 校准至 6.11%。按上表顺序，三类 Brier 分数由 0.10197、0.11967、0.12201 降至 0.09539、0.11118、0.11976。45 组历史训练和 90 份正式或延迟预测均通过独立核查，三项正式分数各有 0/15 个月达到 95%。

## 复现

Python 3.10 依赖见 `open_solar/requirements.txt`。`DATA` 指向含 `gefcom2014_solar/Solar` 的数据根目录，`RELEASE` 含 `evidence/online_bias`、`evidence/canberra_taf`、`references/online_bias/trace` 和原受审快照，`WEATHER` 含下列 CFS、JMA 和 YSCB 目录。YSCB 目录需保留原报文、逐行台账和 `source.json`。冻结模型逐折校验历史预报及天气摘要。[前置档案摘要](upstream_receipt.json)

~~~bash
set -e
repo="$(git rev-parse --show-toplevel)"
method="$repo/docs/protocols/gefcom_prequential_tail"
regional="$repo/docs/protocols/gefcom_regional_residual"
shared="$repo/docs/protocols/gefcom_sydney_taf"
work="$RUN/prequential_source"
study="$RUN/prequential_study"
snapshot="$RELEASE/references/issue_blend/baseline_snapshot.sha256"
git -C "$repo" worktree add --detach "$work" da3ead729e4f94fed15eaf29c07b8ec7f3d8b435
cd "$work"
python -m pip install -r open_solar/requirements.txt
git apply --unidiff-zero --check "$regional/signed_data_fingerprint.patch"
git apply --unidiff-zero "$regional/signed_data_fingerprint.patch"
export PYTHONPATH="$work:$regional:$shared" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$method/test_reproduction.py" -v
mkdir -p "$study"
args=(--release "$RELEASE" --snapshot "$snapshot" --registration "$method/registration.json" \
  --data "$DATA" --cfs "$WEATHER/CFS_four/shortwave_cycles.npz" --cfs-manifest "$WEATHER/CFS_four/shortwave_source.json" \
  --jma "$WEATHER/JMA_operational/australia_six_hourly.npz" --taf "$WEATHER/YSCB_TAF" --output "$study/run")
for phase in fit seal replay; do
  python "$method/prequential_tail.py" "${args[@]}" --phase "$phase"
done
for branch in official_rolling delay_sensitivity; do
  python -m open_solar.gefcom_point_summary --root "$study/run" --branch "$branch" \
    --csv "$study/$branch.csv" --json "$study/$branch.json"
done
printf '0\n' > "$study/run.exit"
python "$method/check_prequential_tail.py" --release "$RELEASE" --snapshot "$snapshot" \
  --run "$study/run" --data "$DATA" --reg "$method/registration.json" --model-source "$method/prequential_tail.py" \
  --cfs "$WEATHER/CFS_four/shortwave_cycles.npz" --jma "$WEATHER/JMA_operational/australia_six_hourly.npz" \
  --taf "$WEATHER/YSCB_TAF/canberra_taf.npz" --output "$study/paired"
~~~

基线配对以 `paired/tail_paired.json` 中每项 `frozen_minus_online` 为准。汇总中的 `previous_operational` 对应 CFS。独立核查沿用[区域数值天气复算](../gefcom_regional_residual/paired_audit.py)及[机场报文复算](../gefcom_sydney_taf/paired.py)。[本目录文件摘要](SHA256SUMS)
