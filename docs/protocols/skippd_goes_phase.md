# Stanford GOES-17 云顶相态对照

训练与测试前固定。采用 NOAA 原始云顶相态，站点周边与上游沿用六个地区。仅使用当地前一日 23:45 起报前至少 45 分钟和 165 分钟已经生成的原始文件。云顶相态业务阶段按 2019 年 5 月 6 日起的 NOAA 临时标准执行。保留覆盖合格像元的液态水、过冷水、混合、冰四类比例，以及两个时刻的差值。有效像元不到 80% 时相态保留缺测。保留原先东侧或西侧云掩膜，沿用四个集合成员、其他天气来源、训练、验证和测试时刻。验证选择后导出全部 288 点，前 96 点由原始电表评分。[NOAA 云顶相态说明](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC01504)

~~~bash
python -m open_solar.goes17_phase --output "$WEATHER/GOES17_phase"
python -m open_solar.check_goes17_phase "$WEATHER/GOES17_phase/stanford_goes17_phase_daily.json" "$RUN/goes17_phase_checks"
for phase in fit test delay; do
  python -m open_solar.cloud_phase_risk "${common[@]}" --phase "$phase" \
    --satellites "$WEATHER/GOES16/stanford_goes16_daily.json" --front-registration docs/protocols/skippd_goes_phase.md \
    --gefs "$WEATHER/GEFS_front/stanford_gefs_front.npz" --gefs-source "$WEATHER/GEFS_front/source.json" \
    --phase-data "$WEATHER/GOES17_phase/stanford_goes17_phase_daily.json" --phase-source "$WEATHER/GOES17_phase/source.json" \
    --calibrate-risk-effect --output "$RUN/phase_east"
done
~~~

西侧对照将 `--satellites` 改为西侧优先云掩膜，指定另一个输出目录。
