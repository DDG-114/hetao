# Stanford 日前集合预报 21 成员对照

在训练和测试导出之前固定实验。同一批 NOAA GEFS 00 UTC 原始报文，在 2018 年 8 月至 2019 年末裁取控制成员和 20 个扰动成员。沿用第 12、18、24、30 小时时效及三个地区。通过原始对象的上传时刻筛选可用成员，延迟复算在此基础上增加 60 分钟。前次四成员的数据、气象量和原始上传时间需逐点复现。

先做四成员与 21 成员的同规格比较，保留相同的区域均值与标准差。独立的一组在 21 成员均值和标准差上加入降水超过 0.5 与 2 毫米的比例、总云量超过 75% 的比例、六小时短波透射率低于 0.5 的比例，以及同一成员从西北上游到屋顶附近的降水变化。两段需要配对的天气量必须同一成员并在起报前取得。短波透射率按对应位置和原六小时窗的晴空辐射归一化。另以四成员运行新增特征作为对照。

保持原风险方法、训练段、验证段和已经多轮检视的 2019 年 9–10 月测试日期。每组的概率树、历史低出力分档均值以及验证段选出的组合，均在导出测试之前固定。输出 288 点，取首 96 点与原始分钟电表聚合值逐点评分。对全成员增加 60 分钟传输时间的结果也独立保存。

另做固定的季节加权对照。用四个等间隔季节中心和 55 天的衰减窗加权训练，基础权重为 0.35。起报时按次日所在日期混合四季概率修正，验证段比较整年风险和等权混合方案。权重训练只见验证前的历史电表。

先准备源核对所需的原四成员档，再补足 21 成员。使用相似日一节的共同参数和两种卫星原始档案。

~~~bash
python -m open_solar.gefs_front21 --base-four "$WEATHER/GEFS_front" --output "$WEATHER/GEFS_front21"
python -m open_solar.verify_seed_subset "$WEATHER/GEFS_front" "$WEATHER/GEFS_front21" "$RUN/gefs_seed_check.json"
python -m open_solar.gefs_new_members_pilot --output "$RUN/gefs_added_member_originals.json"
python -m open_solar.verify_gefs_front "$WEATHER/GEFS_front21" "$RUN/gefs_added_member_originals.json" "$RUN/gefs_full_checks.json"
for phase in fit test delay; do
  python -m open_solar.gefs_member_model "${common[@]}" --phase "$phase" \
    --satellites "$WEATHER/GOES16/stanford_goes16_daily.json" --front-registration docs/protocols/skippd_gefs_members.md \
    --gefs "$WEATHER/GEFS_front21/stanford_gefs_front.npz" --gefs-source "$WEATHER/GEFS_front21/source.json" \
    --calibrate-risk-effect --member-count 21 --member-events --seasonal-risk --output "$RUN/members_21_seasonal"
done
~~~

单独对照成员统计量时省略 `--member-events` 和 `--seasonal-risk`，只加事件比例时使用前者。四成员对照把 `--member-count` 改为 4，并指定原四成员输入与来源。每组使用新的输出目录。断点缓存最后一行因停止进程只写了一部分时，先用 `python -m open_solar.repair_gefs_partial` 修复该目录，再用相同输入和命令继续。
