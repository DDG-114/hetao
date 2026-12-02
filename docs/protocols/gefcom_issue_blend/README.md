# GEFCom 历史预测融合与区域误差归因

比较三类融合和现有滚动电表订正。每个任务从原赛之前已保存的九支预测读取历史训练样本，按起报日分成前 60% 拟合、后 40% 选型，并在尾部剔除 36 小时。冻结后的候选仅用 15 个原赛月检验。核对每支输入的起报、目标时段、原电表缺测掩码和旧校验摘要。45 组冻结记录和 90 份逐点预测覆盖第 4 小时、UTC 日前和东澳当地日前，以及各分量保守延迟回放。[预登记](registration.md)

| 时域 | 滚动电表订正 | 时间顺序融合 | 差值（百分点） | 95% 配对区间 |
|---|---:|---:|---:|---:|
| 第 4 小时 | 92.1162% | 92.0992% | −0.0169 | −0.0508 至 0.0000 |
| UTC 日前 | 91.7071% | 91.7071% | 0.0000 | 0.0000 至 0.0000 |
| 悉尼当地日前 | 91.5094% | 91.4513% | −0.0581 | −0.1719 至 0.0000 |

三个时域均为 0/15 个达标月。配对区间按连续三个原赛月重采样。有改动的正式月份均低于滚动电表订正。[逐点核查](../../results/GEFCom时间顺序融合配对核查.json) · [逐站逐月](../../results/GEFCom时间顺序融合逐站逐月.csv)

## 区域共同误差

在三站都有实测的同一时段，把基准误差分解为一个按站点晴空曲线缩放的共同项和各站剩余误差。共同项对应全体评分点平方误差的 67.36%、68.81% 和 70.38%。从误差里扣除这个由实测反算的共同项，三个时域的诊断均分分别为 95.53%、95.42% 和 95.42%，其中 2013 年 8 月仍只有 92.93%、92.88% 和 92.72%。另一项诊断用实测在九支预测的逐点范围内取最接近值，三项上限只有 92.41%、92.03% 和 91.89%。这两项计算使用目标时段实测，正式预测评分保留上表。[误差归因](../../results/GEFCom区域共同误差归因.json) · [逐站明细](../../results/GEFCom区域误差归因逐站逐月.csv)

## 复现

`$RELEASE` 为保留原始逐点产品、可用性记录与源校验摘要的学校交付目录。`$SNAPSHOT` 使用交付内 `references/issue_blend/baseline_snapshot.sha256`，其 SHA-256 在归因 JSON 中。生成结果到新的独立目录 `$RUN/issue_blend`，随后分别核对逐点输出和复算误差归因。环境依赖见 [open_solar/requirements.txt](../../../open_solar/requirements.txt)。

~~~bash
registration=docs/protocols/gefcom_issue_blend/registration.md
for phase in fit seal replay; do
  python -m open_solar.gefcom_issue_blend --release "$RELEASE" --snapshot "$SNAPSHOT" \
    --data "$DATA" --registration "$registration" --output "$RUN/issue_blend" --phase "$phase" --jobs 12
done
python -m open_solar.verify_issue_blend --release "$RELEASE" --result "$RUN/issue_blend" \
  --output "$RUN/issue_blend_pairing" --jobs 12
python -m open_solar.gefcom_regional_diagnosis --release "$RELEASE" --snapshot "$SNAPSHOT" \
  --output "$RUN/issue_blend_diagnosis" --jobs 12
~~~
