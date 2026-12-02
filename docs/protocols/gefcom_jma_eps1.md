# GEFCom JMA 月尺度集合天气回测

使用京都大学生存圈研究所公开档案中的 JMA 原始 EPS1 GRIB2，每个档案日通常只在指定运行日提供一套集合。档案版本标记为当日 12:00 UTC，含前日和当日 00:00 UTC 初始化的两套 25 成员。提取澳大利亚堪培拉周围 9 个 2.5° 格点的 700/850 hPa 日平均相对湿度及全天降水量。先验证成员、等压层、网格、版次、日尺度时段，再按三个电站的论文坐标，对近邻四个格点作距离加权。使用集合均值、标准差、中高湿度频次、小雨及较大降水概率以及三个变量的联合湿润频次作日尺度特征。

以三个原始文件的 HTTP Last-Modified 最大值作为镜像可核验的保守落档时刻。主回测另外要求距版本标记至少 6 小时，固定同一权重进行至少 24 小时的时间敏感性复算。仅取起报当时已有、两个初始化群都覆盖目标 UTC 日的最新同一版本。新增变量不足时，保留基线并允许回归模型处理缺值。预报日按原生报文中的 24 小时统计结束时刻核对。两个起报制度沿用上一轮的 UTC 23:00 和澳东当地 23:00，保持时区转换及夏令时，四小时的逐小时起报亦保持原任务时点。

按原任务训练段拟合两支同规格梯度提升残差回归器。一支使用已有天气和物理特征，另一支额外使用 JMA 集合特征。共同参考模型为已冻结的 NOAA CFSv2 多周期实验。训练与验证分界、评分掩码、时间步长和权重由原任务定义，权重只按验证段冻结，各预测行与冻结基线按站点、起报和有效时刻逐点复核。正式报告逐月分别计算第四小时精度、UTC 日前前 24 小时精度及澳东当地日前前 24 小时精度。

[JMA 2013 数值预报系统原始说明](https://www.jma.go.jp/jma/jma-eng/jma-center/nwp/outline2013-nwp/pdf/outline2013_03.pdf#page=22)

[京都大学公开原始归档样本](https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/2013/04/01/)

## 复现

沿用多周期短波实验的 `geo_common` 参数和已冻结的站点及短波模型。用 ecCodes 独立核对三次完整发行版，再按已有评分行核对集合覆盖和原始文件时刻。

~~~bash
python -m pip install eccodes
python -m open_solar.jma_eps --output "$WEATHER/JMA_EPS1/archive"
python -m open_solar.fetch_eps_native --output "$RUN/eps_native" \
  --compact "$WEATHER/JMA_EPS1/archive" 2012-04-19 2013-04-01 2014-06-29
python -m open_solar.eps_coverage --source "$WEATHER/JMA_EPS1/archive" \
  --reference "$RUN/cfs_shortwave" --output "$RUN/eps_coverage.json"
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_eps1 "${geo_common[@]}" --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" \
    --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --eps-dataset "$WEATHER/JMA_EPS1/archive/canberra_jma_eps.npz" \
    --eps-manifest "$WEATHER/JMA_EPS1/archive/source.json" \
    --eps-registration docs/protocols/gefcom_jma_eps1.md \
    --native-checks "$RUN/eps_native/native_checks.json" --output "$RUN/jma_eps1"
done
python -m open_solar.summarize_eps --output "$RUN/jma_eps1" --coverage "$RUN/eps_coverage.json"
~~~
