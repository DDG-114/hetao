# Stanford 集合预报的前后两期订正

训练与测试前固定。使用 2018 年 8 月至 2019 年末的控制成员和 p01、p08、p15。配对最新 00 UTC 预报第 12、18、24、30 小时和前一个 18 UTC 周期第 18、24、30、36 小时。两组资料的六小时生效区间必须完全相同。按每份原始对象的真实上传时刻筛选，另用 60 分钟传输缓冲复算。

对同时可用的同成员同地点，计算降水、总云量和短波辐射修订的均值与标准差。另纳入降水上调至少 0.5 毫米、云量上调至少 10 个百分点、短波下调至少 35 W/m² 的成员比例。校准低出力风险的方法、训练日期、验证日期和评估时刻沿用已登记实验。核对每次起报所用天气的最晚原始上传时间和分钟电表真值。前夜云掩膜按已登记的东侧基准与西侧优先两种回放。

沿用相似日一节的 `common` 参数。核对两期数据及上传回执的命令如下。

~~~bash
python -m open_solar.gefs_prior18 --output "$WEATHER/GEFS_prior18"
python -m open_solar.gefs_prior18_pilot --output "$RUN/gefs_prior18_originals.json"
python -m open_solar.verify_gefs_prior18 "$WEATHER/GEFS_prior18" "$RUN/gefs_prior18_originals.json" "$RUN/gefs_prior18_checks.json"
python -m open_solar.compare_gefs_cycles "$WEATHER/GEFS_prior18/stanford_gefs_front.npz" \
  "$WEATHER/GEFS_front/stanford_gefs_front.npz" "$RUN/gefs_revision_pairs.json"
for phase in fit test delay; do
  python -m open_solar.gefs_revision "${common[@]}" --phase "$phase" \
    --satellites "$WEATHER/GOES_west_priority/stanford_goes_west_priority.json" \
    --front-registration docs/protocols/skippd_gefs_revision.md \
    --gefs "$WEATHER/GEFS_front/stanford_gefs_front.npz" --gefs-source "$WEATHER/GEFS_front/source.json" \
    --prior-gefs "$WEATHER/GEFS_prior18/stanford_gefs_front.npz" --prior-source "$WEATHER/GEFS_prior18/source.json" \
    --calibrate-risk-effect --output "$RUN/revision_west"
done
~~~

东侧对照把 `--satellites` 换为未合并的 GOES-16 云掩膜，并改用新的输出目录。
