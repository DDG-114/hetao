# GEFCom 近月电表滚动偏差订正

以已冻结的堪培拉机场方案为对照，按任务重放原验证、30% 任务段和正式原赛月。只使用同一站点的已完成白天电表区间。每个历史残差来自原本在目标开始前已发出的预测。固定 28 天追溯、9 天时间半衰期和晴空归一化出力相似度阈值 0.2。相似度和时间合并后按等效样本量收缩。每个任务在其原验证段选择一项权重。主回放按小时区间结束即可读表。在敏感性回放中，原赛月同批次改用额外 60 分钟电表延迟和 180 分钟机场天气对照，月初已保存的先前历史预测仍取原 60 分钟机场天气版本。

冻结权重应用时保留原输出、起报和评分掩码。没有足够样本或未进入评分区间时保留原预测。逐点记录真正用到的最新电表时刻、历史覆盖和估计修正值。独立审计了 135 个产品并重新计算了其中 4,677 个点的历史选择、权重和修正。[冻结规则](registration.md) · [配对复核](../../results/GEFCom电表滚动订正配对核查.json)

| 15 个原赛月等权 RMSE 准确率 | 第 4 小时 | UTC 日前 | 东澳当地日前 |
| --- | ---: | ---: | ---: |
| 原堪培拉方案 | 92.0841% | 91.6902% | 91.4778% |
| 滚动订正 | **92.1162%** | **91.7071%** | **91.5094%** |
| 天气及电表延迟下的滚动订正 | 92.1092% | 91.7020% | 91.5152% |

主场景的三个配对区间均包含零。正式三项各有 0/15 个评分月达 95%。敏感性场景与同延迟的堪培拉模型比较，东澳当地日前增量为 0.0494 个百分点，95% 配对区间从 +0.0069 到 +0.1052。[正规回测月表](../../results/GEFCom电表滚动订正逐站逐月.csv)

## 复现

沿用[多周期天气实验](../gefcom_cfs_shortwave.md)的 `geo_common` 和[堪培拉机场回测](../gefcom_canberra_taf.md)的原始输入、模型和整月导出。把环境或当前工作目录指向包含冻结代码 `gefcom_ir4.py` 的准确版本。该文件在本发布中维持堪培拉模型当时已签名的版本。以下从仓库根目录运行。

~~~bash
method="$PWD/docs/protocols/gefcom_online_bias"
for phase in test official delay; do
  python -m open_solar.export_canberra_replay "${geo_common[@]}" --flux-interval --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md \
    --band-registration docs/protocols/gefcom_canberra_taf.md \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --native-checks "$RUN/cfs_interval_native/native_interval_clocks.json" \
    --canberra-taf "$WEATHER/YSCB_TAF" --output "$RUN/canberra_taf" --trace-output "$RUN/online_trace"
done
for phase in fit seal replay; do
  python -m open_solar.gefcom_online_bias --phase "$phase" --data "$DATA" \
    --trace "$RUN/online_trace" --baseline "$RUN/canberra_taf" \
    --registration "$method/registration.md" --output "$RUN/online_bias"
done
python "$method/check_online_bias_pair.py" --root "$RUN/online_bias" \
  --trace "$RUN/online_trace" --baseline "$RUN/canberra_taf" --output "$RUN/online_bias_audit"
~~~
