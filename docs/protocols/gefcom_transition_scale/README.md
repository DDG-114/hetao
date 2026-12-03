# GEFCom 云况变化修正

用原赛前已签发的滚动电表订正预测和随后取得的实测，拟合一层带约束的出力修正。几何对照使用太阳高度、站点、提前量和原预测幅度。云况方案增加已发布 CFS、JMA 的透过率、更新方向和分歧。各折按原赛前 2 至 3 个按时间顺序排列的 UTC 日历月验证，训练标签在相应验证期开始前完成。首次正式起报前留出 36 小时。入选需在多数验证月提高准确率，且平均提高至少 0.015 个百分点。[原始预登记](registration.json)

预登记同时包含 50% 云况修正的固定实验组。该组沿用原先 45 组模型及所有正式月份的已冻结候选值。完整导出包含第 4 小时产品的 4 步和日前产品的 72 步。第 4 小时及日前前 24 小时的原评分点使用半修正，全部非评分步逐点沿用原滚动电表订正。低太阳高度或天气缺失的评分步也沿用原预测。固定组及逐月选出的模型各有独立档案，固定组无需重新训练或逐月选型。[固定导出规范](fixed_arm.json)

## 15 个正式月的原始电表评分

| 评分项 | 逐月验证选出 | 固定 50% | 固定组较先前最强冻结模型 | 固定组延迟回放 |
| --- | ---: | ---: | ---: | ---: |
| UTC 第 4 小时 | 92.1116% | 92.1829% | +0.0667 个百分点 | 92.1731% |
| UTC 日前 | 91.7480% | 91.8258% | +0.0778 个百分点 | 91.8181% |
| 悉尼当地日前 | 91.5586% | 91.6391% | +0.0620 个百分点 | 91.6619% |

固定组相对先前最强冻结模型的主回放配对 95% 三个月区块区间依次为 +0.0335 至 +0.1081、+0.0260 至 +0.1361、+0.0080 至 +0.1169 个百分点。三项均为 0/15 个月达到 95%。主回放的最强冻结对照依次为滚动电表订正、逐月验证选出的云况修正、逐期大幅误差校准。固定组较精确滚动电表基线的主回放增量依次为 +0.0667、+0.1187、+0.1297 个百分点。附另外一组按当时公开各产品基线的逐月配对结果。[分支与对照名录](fixed_arm.json)

独立核验固定组 90 份预测共 649,080 行，454,518 个非评分步保持原值。原始目标时段、缺失掩码和逐点电表值与原赛一致。主回放和延迟回放的 CFS 均预留 12 小时，JMA 用原件时间，机场预报分别预留 60 和 180 分钟，原滚动订正电表分别预留 0 和 60 分钟。[文件和核验摘要](reproduction_receipt.json)

## 复现

使用 Python 3.10，按 `open_solar/requirements.txt` 安装依赖。`DATA` 含 `gefcom2014_solar/Solar`，`WEATHER` 含原 CFS、JMA 和 YSCB 文件，`RELEASE` 含[逐期大幅误差校准实验](../gefcom_prequential_tail/README.md)所用的预测、气象时序、历史签名与原始快照。额外保留 `references/prequential_tail/tail_paired.json` 和 `evidence/prequential_tail` 供原样配对。`RUN` 为新结果目录。

~~~bash
set -e
repo="$(git rev-parse --show-toplevel)"
method="$repo/docs/protocols/gefcom_transition_scale"
prior="$repo/docs/protocols/gefcom_prequential_tail"
regional="$repo/docs/protocols/gefcom_regional_residual"
shared="$repo/docs/protocols/gefcom_sydney_taf"
work="$RUN/transition_source"
calendar="$RUN/transition_calendar"
fixed="$RUN/transition_fixed"
snapshot="$RELEASE/references/issue_blend/baseline_snapshot.sha256"
git -C "$repo" worktree add --detach "$work" 485782fd24791ac44d687fc0cbd4acadeeef1761
cd "$work"
python -m pip install -r open_solar/requirements.txt
git apply --unidiff-zero --check "$regional/signed_data_fingerprint.patch"
git apply --unidiff-zero "$regional/signed_data_fingerprint.patch"
export PYTHONPATH="$work:$prior:$regional:$shared" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$calendar" "$fixed"
args=(--release "$RELEASE" --snapshot "$snapshot" --registration "$prior/registration.json" \
  --transition-registration "$method/registration.json" --data "$DATA" --output "$calendar/run" \
  --cfs "$WEATHER/CFS_four/shortwave_cycles.npz" --cfs-manifest "$WEATHER/CFS_four/shortwave_source.json" \
  --jma "$WEATHER/JMA_operational/australia_six_hourly.npz" --taf "$WEATHER/YSCB_TAF")
for phase in fit seal replay; do
  python "$method/transition_scale.py" "${args[@]}" --phase "$phase"
done
printf '0\n' > "$calendar/run.exit"
python "$method/check_transition.py" --release "$RELEASE" --snapshot "$snapshot" --run "$calendar/run" \
  --data "$DATA" --reg "$method/registration.json" --model-source "$method/transition_scale.py" \
  --cfs "$WEATHER/CFS_four/shortwave_cycles.npz" --jma "$WEATHER/JMA_operational/australia_six_hourly.npz" \
  --taf "$WEATHER/YSCB_TAF/canberra_taf.npz" --output "$calendar/paired"
~~~

固定组导出需要原封存的逐月模型目录 `CALENDAR_ARCHIVE` 和配对核查 `CALENDAR_RECEIPT`，因为 `fixed_arm.json` 校验原文件摘要。模型目录内保留 `selection.json`，每个评分分支下保留 `test_predictions.csv.gz` 和 `transition_scale_trace.csv.gz`。新运行可能带有不同的压缩文件元数据，原封存文件是固定组导出的签名输入。

~~~bash
python "$method/export_fixed_arm.py" --release "$RELEASE" --data "$DATA" --calendar "$CALENDAR_ARCHIVE" \
  --calendar-receipt "$CALENDAR_RECEIPT" --transition-registration "$method/registration.json" \
  --spec "$method/fixed_arm.json" --output "$fixed/run"
printf '0\n' > "$fixed/run.exit"
python "$method/check_fixed_arm.py" --run "$fixed/run" --release "$RELEASE" --data "$DATA" \
  --calendar "$CALENDAR_ARCHIVE" --calendar-receipt "$CALENDAR_RECEIPT" --spec "$method/fixed_arm.json" \
  --taf "$WEATHER/YSCB_TAF/canberra_taf.npz" --output "$fixed/paired"
~~~

在干净基线上复训第 14 项任务后，三种产品的模型和选模记录逐字节一致，正式及延迟回放的 6 份预测也逐字节一致。独立重导出的 90 份固定组预测逐项核对一致。

逐月选定模型的配对结果位于 `calendar/paired/transition_paired.json`，固定组结果位于 `fixed/paired/fixed_arm_paired.json`。固定目录中的 `fixed_arm_manifest.json` 绑定所有完整预测回执。[本目录文件摘要](SHA256SUMS)
