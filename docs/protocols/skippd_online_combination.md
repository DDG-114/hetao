# Stanford 按近期误差更新日前组合

既有七地辐射、邻站业务指导、屋顶人工云量和历史相似日预测覆盖同一测试首日。本轮在训练前固定四个来源和对齐规则。每个来源先在原有训练与验证方案中固定，重新生成各自验证段的日前预测。保留每个起报后第 1 至 96 点，只用实际时刻和完整分钟电表形成监督。

在前一日 23:45 起报时，使用前面已完成的日照发电区间评估各模型误差，用 7 或 21 天半衰期降低旧日期权重。另一组按四套预报在当地 08–11、11–14、14–17 时的预报曲线差异，加大对相似历史日期的权重。白天依照屋顶晴空幅度确定。参与动态权重的最后一次实际电表区间不得越过起报时刻。验证段选定半衰期、误差权重及是否使用动态组合，随后保存选择。两个月用等权平均和最差月份评分。

另给出回放结束后逐日挑选最小误差方案的可达上限，仅用于定位模型互补性。实际精度由每个起报的因果组合独立以原始电表打分。输出每天 288 点，后两天沿用既有辐射模型，首日按 96 点进行火花奖评分。此轮沿用前序实验使用过的测试日期。

沿用相似日与卫星回放的 `common`，以及此前三个分支的验证选择记录。

~~~bash
for stage in fit test; do
  python -m open_solar.adaptive_day "${common[@]}" --stage "$stage" \
    --mos-fit "$RUN/mos/skippd_2019/d1" --mos-registration docs/protocols/skippd_station_guidance.md \
    --ndfd-fit "$RUN/ndfd/skippd_2019/d1" --analogue-fit "$RUN/analogue/skippd_2019/d1" \
    --adaptive-registration docs/protocols/skippd_online_combination.md --output "$RUN/adaptive_day"
done
python -m open_solar.selection_headroom --root "$DELIVERY" --output "$RUN/selection_headroom"
~~~
