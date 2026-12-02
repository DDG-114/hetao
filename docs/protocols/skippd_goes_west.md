# Stanford 使用西侧卫星云掩膜

本轮在训练和验证前固定。业务 GOES-17 从 2019 年 2 月 12 日在西侧运行。云掩膜从 2019 年 5 月 6 日达到 NOAA 的临时业务标准。以这一天为西侧掩膜最早扫描日期。[西侧业务运行声明](https://www.ospo.noaa.gov/data/messages/2019/MSG0431804.html) · [NOAA 临时标准](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC01503)

在同一当地 23:45 起报下，保留提前 45、90 和 165 分钟的云掩膜。GOES-17 当天三个时段的六地区均有可用数据时，采用西侧原报文。其他日期保留 GOES-16 原报文。只改变起报前的原始来源。日期、区域、时间缓冲、数值天气、历史电表、风险模型和验证规则均与东侧方案一致。

固定四成员与全成员两组。训练、验证与测试使用既定切分，报告两个测试月、延迟复算、按选择保留的每个卫星原始报文以及逐点天气可用性。不用待预测日卫星图。

~~~bash
python -m open_solar.goes_cloud --platform 17 --output "$WEATHER/GOES17" --jobs 12
python -m open_solar.check_goes_cloud "$WEATHER/GOES17/stanford_goes17_daily.json" "$RUN/goes17_checks"
python -m open_solar.goes_west_priority --east "$WEATHER/GOES16/stanford_goes16_daily.json" \
  --west "$WEATHER/GOES17/stanford_goes17_daily.json" --output "$WEATHER/GOES_west_priority"
~~~

沿用集合成员实验。将 `--satellites` 改为合并后的 `stanford_goes_west_priority.json`，将 `--front-registration` 指向本文件。四成员与全成员分别按原始均值和标准差对照，省略额外的成员事件与季节开关。
