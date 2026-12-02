# Stanford 屋顶网格的逐时段降水风险

使用 NWS 原始 NDFD 太平洋西南 5.08 公里和全美 2.54 公里业务报文，在 Stanford 屋顶和周边六处固定位置提取 12 小时降水概率及 6 小时累积降水。时段沿用原生开始和结束时刻，照历次起报的当地 23:45 构造 288 个 15 分钟预测点，首日按原始电表的 96 个时点评分。每个点只读包含其有效区间中心的原生降水时段。优先使用同样时段的 2.54 公里格点，缺测时回退 5.08 公里。两个缓冲档分别在 45 分钟和 105 分钟前判定可用输入，使用原始对象文件名、原始 WMO 文本时刻和内嵌 GRIB 起算时刻的最大值。

训练期用相同模型规格和早期电表，匹配冷暖季以及加或不加降水风险的两个模型。保留当前西侧云掩膜加 GEFS 时次订正的冻结对照。验证只在 2019 年 8 月 9 日至 9 月 12 日进行，最低月评分优先，其次比较验证月均。对照须重现原成绩；验证选定增量后固定权重，在相同测试日期和原始电表掩码上对照并复算更严格发布延迟。评分和校验分别保留有 PoP 与 QPF 的实测点数。

### 原报文与开发期对照

从 NCEI 原档读太平洋西南和全美网格的降水概率与液态当量，原报文保留字段摘要和三个时间戳。积累时段由 GRIB 第二版第 4 节核定。按早期干湿差异另做四个严格按时间前推的开发期对照。湿时段用起报前原报文定义为屋顶 PoP 至少 20% 或 QPF 至少 1 mm，同时要求目标时段有日照及完整电表。每个块只从该块第一次起报前已结算的功率拟合风险分类器。[NCEI 原档](https://www.ncei.noaa.gov/products/weather-climate-models/national-digital-forecast-database) · [NWS 预报字段说明](https://digital.weather.gov/staticpages/definitions.php)

下列命令使用已准备的 NDFD 云量目录及前后两期 GEFS 的 `common` 运行参数。正式开发期比较截至 2019 年 9 月 12 日，完整天气档案另覆盖至 2019 年末。

~~~bash
python -m open_solar.ndfd_precip --folder "$WEATHER/NDFD_precip" --existing-catalog "$WEATHER/NDFD/catalog" \
  --start 2018-08-01 --end 2019-09-12 --output "$WEATHER/NDFD_precip/pretest" --grid all --keep-raw
python -m open_solar.verify_ndfd_precip "$WEATHER/NDFD_precip/pretest" "$WEATHER/NDFD_precip"
for experiment in ndfd_rain_risk wet_pretest; do
  python -m "open_solar.$experiment" "${common[@]}" --phase fit \
    --rain "$WEATHER/NDFD_precip/pretest" \
    --satellites "$WEATHER/GOES_west_priority/stanford_goes_west_priority.json" \
    --front-registration docs/protocols/skippd_issued_precip.md \
    --gefs "$WEATHER/GEFS_front/stanford_gefs_front.npz" --gefs-source "$WEATHER/GEFS_front/source.json" \
    --prior-gefs "$WEATHER/GEFS_prior18/stanford_gefs_front.npz" --prior-source "$WEATHER/GEFS_prior18/source.json" \
    --incumbent-risk-fit "$RUN/revision_west/skippd_2019/d1" --calibrate-risk-effect --output "$RUN/$experiment"
done
~~~
