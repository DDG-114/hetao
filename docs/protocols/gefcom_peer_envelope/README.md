# GEFCom 用邻站已结束电表检验持续出力变化

每次起报按三个站历史电表的实际区间结束时刻构造特征。先用同小时另外两站的晴空归一化出力排查区域共同影响，再对比本站近 3 或 10 日相对出力与更早一段的参考。只有邻站均有实测、符合亮度和相似度规则才使用。此指标用于估计场站持续相对变化，电表本身不足以确认设备故障。冻结候选使用原赛前时间顺序验证，主场景即时获得已结束电表，敏感性加入 60 分钟接收延迟。[预登记](registration.md) · [同行方法原论文](https://doi.org/10.1002/pip.3558)

正式第 4 小时、UTC 日前、悉尼当地日前为 **92.1196%、91.7096%、91.5086%**，分别比同样点的滚动电表基线相差 +0.0034、+0.0025、−0.0008 个百分点，三个配对区间均跨零。附加到样本外大误差模型的固定同权重对照，UTC 日前提高 +0.0023 个百分点，悉尼当地日前下降 −0.0051 个百分点。45 组历史选择及 90 份完整预测逐一重建了可用日和最后参与的电表时刻，三个时域各有 0/15 个达标月。[逐点配对核查](../../results/GEFCom邻站电表状态配对核查.json) · [逐站逐月](../../results/GEFCom邻站电表状态逐站逐月.csv)

## 复现

`$SNAPSHOT` 为学校交付目录 `references/peer_envelope/prior_manifest.sha256`，`$RELEASE` 包含原预测及原始电表。三个阶段保持同一项目源文件和独立输出目录。

~~~bash
reg=docs/protocols/gefcom_peer_envelope/registration.md
for phase in fit seal replay; do
  python -m open_solar.gefcom_peer_envelope --release "$RELEASE" --snapshot "$SNAPSHOT" \
    --registration "$reg" --data "$DATA" --output "$RUN/peer_envelope" --phase "$phase"
done
python -m open_solar.verify_peer_envelope --release "$RELEASE" --snapshot "$SNAPSHOT" \
  --registration "$reg" --source open_solar/gefcom_peer_envelope.py \
  --result "$RUN/peer_envelope" --output "$RUN/peer_envelope_audit"
~~~
