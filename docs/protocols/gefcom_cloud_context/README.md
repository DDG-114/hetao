# GEFCom 卫星云区形态与位移

固定同一套已经完成扫描的 MTSAT IR1 影像和同一滚动订正基线。三支回归器依次读取站点附近云况、周边云带形态，以及顺逆风方向和反推来的云区温差。各折只用原赛前历史及已结束的电表真值，按时间留出后 40% 做选择。第 4 小时、UTC 日前和悉尼当地日前分别在 2、3、4 个任务启用任一影像修正。影像入参主回放采用名义时刻后 120 分钟，敏感性回放采用 210 分钟，均包含 30 分钟的扫描完成缓冲。[预登记](registration.md)

| 原赛正式时域 | 基线 | 验证冻结的影像模型 | 差值（百分点） | 95% 配对区间 |
|---|---:|---:|---:|---:|
| UTC 第 4 小时 | 92.1162% | 92.1119% | −0.0043 | −0.0660 至 +0.0531 |
| UTC 日前 | 91.7071% | 91.6582% | −0.0489 | −0.1015 至 0 |
| 悉尼当地日前 | 91.5094% | 91.4232% | −0.0862 | −0.1776 至 −0.0142 |

三项的正式达标月均为 0/15。每折按原始电表、站点、起报、目标区间和原赛缺测掩码逐点对照。独立重算全部 90 份预测的最新可用扫描、前一张扫描、白天支持范围、各候选分数和冻结选择。固定全量使用方向特征的结果在三个时域均高于单用局地影像，但均低于滚动订正。[逐点核查](../../results/GEFCom卫星云区形态配对核查.json) · [逐站逐月](../../results/GEFCom卫星云区形态逐站逐月.csv)

## 复现

`$RELEASE` 指学校保留前代完整基线和原始天气的目录，`$SNAPSHOT` 指 `references/cloud_context/prior_snapshot.sha256`。另用 `$DATA` 指定原始竞赛资料目录。输出生成到独立的 `$RUN/cloud_context`。

~~~bash
config=docs/protocols/gefcom_cloud_context/registration.md
for phase in fit seal replay; do
  python -m open_solar.gefcom_cloud_context --release "$RELEASE" --snapshot "$SNAPSHOT" \
    --registration "$config" --data "$DATA" --output "$RUN/cloud_context" --phase "$phase" --jobs 12
done
python -m open_solar.verify_cloud_context --release "$RELEASE" --result "$RUN/cloud_context" \
  --snapshot "$SNAPSHOT" --source open_solar/gefcom_cloud_context.py --registration "$config" \
  --output "$RUN/cloud_context_audit"
~~~
