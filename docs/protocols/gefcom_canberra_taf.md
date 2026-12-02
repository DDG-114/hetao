# GEFCom 堪培拉机场业务天气预报

从 Ogimet 下载 YSCB 原始机场预报 TAF，覆盖 2012 年 3 月 26 日至 2014 年 6 月 30 日。每个天气版本取原报文 DDHHMMZ 与归档时刻中较晚者，主回放预留 60 分钟，延迟回放预留 180 分钟。发生归档冲突或有权威 NIL 时禁用相关版本。完整目标小时须落在一个已发布预报的有效窗内。按原报文解释低云量、云底、能见度、风、雨雾和雷暴。变更组中仅 PROB 使用原文概率，TEMPO、INTER 和 BECMG 的 0.5 表示有变更组。机场距三站约 9、15 和 25 公里。[Ogimet 原报文入口](https://ogimet.com/gettafor_help.phtml.en) · [澳大利亚气象局报文格式](https://www.bom.gov.au/aviation/data/education/TAF_METAR_SPECI_reference_card.pdf)

对照和新增 TAF 的残差回归均保留同一 CFS 短波窗口。各任务用自己的训练和验证段拟合并冻结权重。原赛月按同一起报、评分窗、原始电表和预测发布时间复核。延迟只施加到 TAF，前置 CFS 特征仍使用 12 小时假设。

从 Ogimet 原始接口查询 `icao=YSCB`、`begin=201203260000`、`end=201406302359`、`lang=eng`、`header=yes`。如分段下载，使用互不重叠的 UTC 起止日期，按日期顺序保留原始响应。沿用[多周期短波实验](gefcom_cfs_shortwave.md)的 `geo_common` 和[短波窗口实验](gefcom_cfs_interval.md)的原件校验。

~~~bash
python -m open_solar.aus_taf "$WEATHER/YSCB_TAF/yscb_range.ogimet" "$WEATHER/YSCB_TAF"
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_ir4 "${geo_common[@]}" --flux-interval --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md \
    --band-registration docs/protocols/gefcom_canberra_taf.md \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --native-checks "$RUN/cfs_interval_native/native_interval_clocks.json" \
    --canberra-taf "$WEATHER/YSCB_TAF" --output "$RUN/canberra_taf"
done
~~~
