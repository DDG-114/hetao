# GEFCom2014 光伏与 Stanford SKIPP’D 回测

本目录按预测发布时间回放电站功率，输出逐点预测、逐站逐月精度、模型配置与原始真值复核结果。国网 12 卡程序有独立入口。

## 当前复核结果

按 PPT 的 30.0 kW 口径，Stanford 在两个有实测的测试月均达到三个时域的门槛。15 分钟两月等权 MAE / RMSE 准确率为 **99.17% / 97.40%**，屋顶几何形状订正将第 4 小时两月等权准确率提高到 **95.60%**，9 月 **95.0606%**、10 月 **96.1342%**。[第 4 小时逐点核验](protocols/skippd_lead_shape/README.md) 冻结的低辐照幅度订正把日前两月等权成绩提高到 **95.42%**，9 月为 **95.14%**，10 月为 **95.70%**。按数据论文的 30.1 kW-DC 复算，日前为 95.16% 和 95.72%。11 月和 12 月继续输出预测，原电表在这两个月没有实测评分点。[逐月装机容量复核](results/Stanford按额定容量逐月.csv) · [低辐照订正复现](protocols/skippd_gefs_amplitude/README.md) · [数据作者论文，第 5 页](https://arxiv.org/pdf/2207.00913)

GEFCom 的预登记半力度云况修正按原始电表复算，第 4 小时、UTC 日前、东澳当地日前为 **92.1829%、91.8258%、91.6391%**，各有 **0/15** 个月达到 95%。原赛电表每站有 19,704 条小时标签，正式 15 分钟评分需取得同站同期高频功率。[固定组和历史选型成绩](#gefcom-云况变化正则订正与固定半力度回放) · [CSIRO 电表来源](protocols/gefcom_meter_origin.md)

九支预报的时间顺序融合和三站区域残差模型均已在 15 个原赛月验证。这两项当时均低于滚动电表订正。按晴空出力折算的三站共同偏差解释了三个时域 **67.36%–70.38%** 的平方误差。[回测和误差归因](#gefcom-时间顺序融合与三站区域残差)

较新的同期卫星风在白天配对影像上显示第 3、4 小时改善。单独的正式电表回放使用赛前数据冻结订正幅度。[卫星影像与原始报文对照](#gefcom-卫星云区形态大幅误差和原始云运动)

![Stanford 两个有实测月份相对门槛的差距，以及 GEFCom 15 个原赛月的三站平均准确率](results/光伏月度精度.png)

## 数据与评分

| 数据 | 输入和时间约定 | 短临 | 第 4 小时 | 日前 |
|---|---|---|---|---|
| SKIPP’D | 额定 30.1 kW-DC，原模型训练按 30.0 kW 归一化。当地功率分钟记录表示从该分钟开始的平均值，连续 15 条生成一个标签 | 输出 1 点 | 输出 16 点，评第 13–16 点 | 当地前日 23:45 起报，次日零时开始输出 288 点，评前 96 点 |
| GEFCom2014 Solar | 三个匿名区域的归一化功率，小时记录按区间结束时刻处理。15 个逐渐延长的任务各自按时间切分 | 按原始分辨率输出 1 小时 | 输出 4 个小时值，评第 4 个 | 前日 23:00 UTC 起报，次日 00:00 UTC 开始输出 72 个小时值，评前 24 个 |

在每站每个目标月计算 `100 × (1 − MAE / 装机容量)` 和 `100 × (1 − RMSE / 装机容量)`，先对有观测的月份等权，再对站点等权。GEFCom 各任务分别评分，报告另列 15 个任务的均值。短临门槛为 MAE 准确率 97% 且 RMSE 准确率 96%，第 4 小时和日前的 RMSE 准确率门槛均为 95%。PPT 第 2 页使用“月平均准确率”的表述。报告同时给出有实测月份的等权均值和各月是否达标，并把最低月作为追加优化目标。GEFCom 附报小时 MAE 97% 对照。其逐小时功率不能验证 15 分钟误差。

每个任务使用时间顺序 60% / 10% / 30%。SKIPP’D 主实验以 2019 自然年确定切分边界，实测最后一个完整区间从当地 10 月 27 日 08:45 开始。缺少真值的时段仍出预测，逐月列明计划和有效评分点。另做只在实际观测区间划分的敏感性实验。晴空曲线的电站参数在训练段校准，模型和混合权重在验证段选定，独立命令导出测试预测。

逐文件核对 GEFCom 光伏原包，17 份 CSV 有功率列，其中任务 15 的气象文件也附有重复的历史功率。去重后每站均有 19,704 个实测整点，所有相邻记录间隔都为 60 分钟。原始电表分辨率可用下列命令复查。[原赛附件](https://doi.org/10.1016/j.ijforecast.2016.02.001)

~~~bash
python -m open_solar.meter_resolution GEFCom2014-S_V2.zip gefcom_meter_resolution.json
~~~

GEFCom 的天气只读 12 个预报变量。单次 00 UTC 预报只覆盖当日 24 小时，跨天时复用起报前已知的气象曲线作为历史参考。竞赛文件提供模式起报时刻，实际到站时刻缺失，按竞赛零时周期可用的约定回放。Stanford 气象使用原始 GFS 和 HRRR 同一个起报周期内的预报值。按模式起报后分别延迟 6 小时和 4 小时可用来模拟传输。导出文件保留起报时间、历史功率截止时间、气象周期、目标区间、预测、实测以及评分标记。SKIPP’D 的夜间待机功率保留实测值。

## 准备环境与公开数据

核心运行依赖在 `open_solar/requirements.txt`。增强版实测环境为 Linux、Python 3.10.12 和 scikit-learn 1.7.2，经典版首次运行使用 Python 3.13.9。所用模型为 CPU 梯度提升树和 CatBoost。天气下载另需 `requests` 和 `blosc`，已在同一依赖文件中列出。

~~~bash
python -m pip install -r open_solar/requirements.txt
DATA="$PWD/data/public"
WEATHER="$PWD/data/weather"
RUN="$PWD/runs/public-solar"
mkdir -p "$DATA/gefcom2014_solar" "$DATA/skippd/raw_pv" "$WEATHER/GFS" "$RUN/catalogs"
~~~

将比赛论文补充材料中的 `GEFCom2014 Data/GEFCom2014-S_V2.zip` 解压到 `$DATA/gefcom2014_solar`。目录应包含 `Solar/Task 1/train1.csv` 和 `Solar/Solution to Task 15/Solution to Task 15.csv`。子压缩包的 SHA-256 为 `2265b8df7604ab48a14e215045516c309998ac45db7d9464ca62cffc98269797`。[比赛论文与数据附件](https://doi.org/10.1016/j.ijforecast.2016.02.001)

以下命令获取 2019 功率、逐个起报周期的 GFS 预报与 Stanford 附近的 HRRR 云量、气温。HRRR 默认日期覆盖 2018-12-30 至 2019-12-31，保留单个周期缓存和格点坐标。[Stanford 原始功率](https://purl.stanford.edu/jj716hx9049) · [作者发布的 GFS 数据](https://huggingface.co/datasets/skyimagenet/SKIPPD) · [HRRR 档案](https://mesowest.utah.edu/html/hrrr/)

~~~bash
curl -fL --retry 3 https://stacks.stanford.edu/file/druid:jj716hx9049/2019_pv_raw.csv \
  -o "$DATA/skippd/raw_pv/2019_pv_raw.csv"
REV=0bace3791604e6dbdd46e9f8e3f110e0d41b5aed
for part in train test; do
  file="$part-00000-of-00001.parquet"
  curl -fL --retry 3 "https://huggingface.co/datasets/skyimagenet/SKIPPD/resolve/$REV/GFS/$file" -o "$WEATHER/GFS/$file"
done
python -m open_solar.hrrr --output "$WEATHER/HRRR" --jobs 12
~~~

## 训练、冻结与独立复算

先运行增强模型。两个数据集的运行目录共用，任务和站点数据按各自的时间边界处理。

~~~bash
python -m open_solar.run --dataset gefcom --tasks 1-15 --phase fit --extended --catboost \
  --data "$DATA" --run "$RUN/regional" --jobs 3 --threads 3
python -m open_solar.run --dataset skippd --phase fit --extended --catboost \
  --data "$DATA" --weather "$WEATHER/GFS" --regional "$WEATHER/HRRR/stanford_hrrr.csv.gz" \
  --run "$RUN/regional" --threads 3
python -m open_solar.release catalog --variant regional --run "$RUN/regional" > "$RUN/catalogs/regional.json"
python -m open_solar.release freeze --coverage calendar --catalogs "$RUN/catalogs/regional.json" \
  --output "$RUN/selection_calendar.json"
python -m open_solar.release score --manifest "$RUN/selection_calendar.json" --variant regional \
  --run "$RUN/regional" --data "$DATA" --weather "$WEATHER/GFS" \
  --regional "$WEATHER/HRRR/stanford_hrrr.csv.gz" --jobs 3 --threads 3
~~~

复现同时比较两轮的实验时，在冻结之前加跑经典版本。用 `git worktree add --detach ../hetao-classic f190283` 取出经典版，复制本版的 `open_solar/release.py` 和 `open_solar/audit.py` 到其同名目录。在该工作目录下用 `--phase fit --extended` 分别训练两数据集，名称设为 `classic`，SKIPP’D 传入 `--weather`。将两个 catalog 路径同时传给 freeze（经典版在前），再各自在训练时的代码目录用相同 manifest 和对应 variant 执行 score。评分会校验输入、特征代码和模型权重的摘要。复算既可在增强模型运行内自动完成，也可通过 `python -m open_solar.audit --data "$DATA" --run "$RUN/regional" --dataset skippd --product d1` 单独运行。

复核已封存的首次运行时，增强版的 `data.py`、`features.py` 和 `run.py` 固定在 `aeb2665`，经典版固定在 `f190283`。在单独的复核工作树里可用 `git restore --source=aeb2665 -- open_solar/data.py open_solar/features.py open_solar/run.py` 还原增强版的三个源文件。全新训练使用同一份代码依次完成训练和评分即可。

`--phase baseline` 输出持续性、上一日曲线、最近功率和晴空修正等验证基准。`--coverage available` 在 SKIPP’D 上独立按有观测的时间跨度重做训练、验证和测试。其 catalog 单独用 `--coverage available` 冻结。每个 `frozen.json` 记录训练版本、候选得分、最终权重及文件摘要。

## 外推与多年数据

`python -m open_solar.official_month --data "$DATA" --manifest "$RUN/selection_calendar.json" --run "$RUN/regional" --output "$RUN/official_june"` 使用与任务 15 冻结记录一致的训练代码和模型，在官方单独发布的 2014 年 6 月逐次起报。模拟电站能获得起报前已结束的六月观测，模型参数固定。用官方真值文件独立复算三项小时精度。

`open_solar.multiyear` 用更早年份的相近季节和历史气象再做日前实验。另从 Stanford 下载 [2017 年功率](https://purl.stanford.edu/sm043zf7254) 和 [2018 年功率](https://purl.stanford.edu/fb002mq9407)，放入 `$DATA/skippd/raw_pv`。用 `open_solar.hrrr --from-date 2018-06-01 --through 2018-12-29` 生成更早的临近预报（与主程序相同，使用 `python -m` 执行）。将两个不重叠时段的 HRRR CSV 按行合并并保留一个表头。按两个目标年独立选模，先同时封存两个选择，再分别外推。重复且缺少时钟标记的当地秋季小时按缺测记录。

~~~bash
printf '%s\n' '2018 和 2019 各按自然年切分并独立训练，冻结两年模型后再评分。' > "$RUN/registration.md"
for yr in 2018 2019; do
  python -m open_solar.multiyear --phase fit --year "$yr" --output "$RUN/multiyear" \
    --data "$DATA" --weather "$WEATHER/GFS" --regional "$WEATHER/regional_2018_2019.csv.gz" \
    --registration "$RUN/registration.md"
done
python -m open_solar.multiyear --phase seal --output "$RUN/multiyear"
for yr in 2018 2019; do
  python -m open_solar.multiyear --phase test --year "$yr" --output "$RUN/multiyear" \
    --data "$DATA" --weather "$WEATHER/GFS" --regional "$WEATHER/regional_2018_2019.csv.gz" \
    --registration "$RUN/registration.md"
done
~~~

本轮汇总使用 `open_solar.report`。输入目录按 `selection_calendar.json`、`selection_available.json` 和 `evidence/<variant>/<任务>/<时域>/` 组织，可选 `evidence/official_june` 和 `evidence/multiyear`。它重新校验冻结记录和模型摘要，生成验收汇总、逐任务与逐站逐月 CSV，并为预测和证据文件计算 SHA-256。

~~~bash
python -m unittest discover -s tests -p test_open_solar.py -v
~~~

## 区域辐射追加回测

`open_solar.irradiance` 从 NOAA 公开 GRIB2 索引找到地面向下短波辐射，只取该字段的字节范围。程序检查起报日期、时效、格点、物理单位和数据完整性，保存每条原始消息摘要、站点值与周围 9×9 格平均值、标准差。固定取每日 00 UTC、F12 至 F32 的偶数时效。`open_solar.flux_model` 在同一已发布周期内插值，比较辐射修正与已经冻结的 2019 日前模型。[NOAA HRRR 原始档案](https://registry.opendata.aws/noaa-hrrr-pds/)

~~~bash
python -m pip install eccodes
python -m open_solar.irradiance --output "$WEATHER/HRRR_shortwave" --jobs 6
printf '%s\n' '2019 自然年 6∶1∶3，冻结验证选择后进行区域辐射追加测试。' > "$RUN/shortwave-registration.md"
for phase in fit test; do
  python -m open_solar.flux_model --phase "$phase" --data "$DATA" --weather "$WEATHER/GFS" \
    --regional "$WEATHER/HRRR/stanford_hrrr.csv.gz" --flux "$WEATHER/HRRR_shortwave/stanford_shortwave.csv" \
    --incumbent "$RUN/regional/skippd_2019/d1" --output "$RUN/shortwave" \
    --registration "$RUN/shortwave-registration.md"
done
~~~

附加试验占用同一 2019 测试时期，报告保留首轮冻结结果与追加实验的时间顺序。

## 澳大利亚业务天气追加回测

竞赛 `VAR178` 的原始定义为大气层顶**净**太阳辐射。早期程序用它拟合训练段的太阳时钟，估计位置只作区域先验。追加模型从 NOAA 2012–2014 年实际运行的 CFSv2 天气预报中，提取澳大利亚东部的辐射、晴空辐射、总云量、低云及气温。每日选择前一日 12 UTC 的同一个周期，保留 F12、F18、F24、F30 和 F36 的瞬时值，留出 6 小时发布延迟。每个站和任务只凭训练段决定 5 个天气格点，模型记录里给出与匿名电站配对的预报格点坐标。[NOAA 业务预报来源](https://www.ncei.noaa.gov/products/weather-climate-models/climate-forecast-system) · [逐日历史文件目录](https://www.ncei.noaa.gov/thredds/catalog/model-cfs_v2_for_6h_flxf/catalog.html)

~~~bash
python -m pip install eccodes
python -m open_solar.cfs --output "$WEATHER/CFS" --jobs 5
printf '%s\n' '15 个任务各自按训练段选择天气网格，冻结全部验证选择，再打开测试和六月复核。' > "$RUN/cfs-registration.md"
for phase in fit seal test june; do
  python -m open_solar.cfs_model --phase "$phase" --data "$DATA" --archive "$WEATHER/CFS/australia_cfs.npz" \
    --prior "$RUN/regional" --output "$RUN/cfs" --registration "$RUN/cfs-registration.md" --jobs 3 --threads 3
done
~~~

每次下载仅把选定区域的数值、起报周期、预报时效和原始文件摘要写入逐日缓存。三个时域的追加测试使用同一轮登记的模型和独立评分程序。每个预测文件的 `cfs_cycle_utc` 可复核天气在预测发布时是否已经可用。

## GEFCom 三站朝向与机场云况

三个区的公开面板方位角分别为 38°、327°、31°，倾角分别为 36°、35°、21°。按站计算直射、散射和地面反射辐射，并用训练段拟合各站晴天出力。模型另用堪培拉、沃加沃加、悉尼发布的 106,294 条机场原始气象报文作区域天气参考，剔除订正和同一时刻相互冲突的记录。历史档案记录观测时刻，实际到站时刻缺失。主实验给气象报留出 60 分钟传输时间，另用相同模型检验 180 分钟延迟。[面板参数原表](https://github.com/greenlytics/mqe-forecast/blob/master/data/gefcom2014/README.md) · [气象报来源](https://mesonet.agron.iastate.edu/request/download.phtml?network=AU__ASOS) · [辐射分解公式](https://pvlib-python.readthedocs.io/en/stable/reference/generated/pvlib.irradiance.erbs.html)

~~~bash
python -m open_solar.airport "$WEATHER/METAR"
common=(--data "$DATA" --archive "$WEATHER/CFS/australia_cfs.npz"
  --airport "$WEATHER/METAR/australia_metar.csv" --regional "$RUN/regional"
  --cfs "$RUN/cfs" --registration docs/protocols/gefcom_panel_metar.md)
for phase in fit seal test june delay; do
  python -m open_solar.panel_model --phase "$phase" "${common[@]}" --output "$RUN/panel"
done
python -m open_solar.contest_replay "${common[@]}" --frozen "$RUN/panel" \
  --rolling-registration docs/protocols/gefcom_contest_months.md --output "$RUN/panel/official_rolling"
~~~

15 个时间切分任务等权后，1 小时 MAE / RMSE 为 97.34% / 94.06%，第 4 小时 RMSE 为 91.54%，日前 RMSE 为 90.91%。另外逐月回放 2013 年 4 月至 2014 年 6 月的 15 个不重叠月份，三个时域的 RMSE 分别为 94.19%、91.62%、91.05%。每个模型仅访问当期的气象预测文件与届时已观测的电量。任务 1–14 的计分真值取自下一次公布的实测，任务 15 取自官方最终答案。历史开发中部分日期已用于其他回测。[模型登记](protocols/gefcom_panel_metar.md) · [逐月复核登记](protocols/gefcom_contest_months.md)

## Stanford 日前逐小时辐射与逐日校正

沿用上节 Stanford 辐射实验的冻结模型，将相同 HRRR 00 UTC 周期的地面短波辐射补到每小时。采集器复用此前的偶数时效，逐日补全第 13、15 至 31 小时；可从已完成的日期接续。逐日校正按当地时刻和天气相似程度，从最近 35 天中选取起报前已经测完的功率区间。比较旧模型、纯物理预测、两种校正强度和两种树模型，先看表现最弱验证月的 RMSE，再看验证月均值。[实验登记](protocols/skippd_hourly_irradiance.md) · [NOAA HRRR 档案](https://registry.opendata.aws/noaa-hrrr-pds/)

~~~bash
python -m open_solar.hourly_flux --even "$WEATHER/HRRR_shortwave/stanford_shortwave.csv" \
  --output "$WEATHER/hourly_shortwave" --jobs 5
for phase in fit test; do
  python -m open_solar.stanford_hourly --phase "$phase" --data "$DATA" --weather "$WEATHER/GFS" \
    --regional "$WEATHER/HRRR/stanford_hrrr.csv.gz" --flux "$WEATHER/HRRR_shortwave/stanford_shortwave.csv" \
    --hourly "$WEATHER/hourly_shortwave/stanford_hourly_shortwave.csv" --incumbent "$RUN/regional/skippd_2019/d1" \
    --previous "$RUN/shortwave/skippd_2019/d1" --registration docs/protocols/skippd_hourly_irradiance.md \
    --output "$RUN/hourly"
done
~~~

补全后的 365 天共 7,665 个预报时效均有数据。验证集选用了按相似时段校正历史预测偏差的候选。2019 年有实测的两个月等权，日前 RMSE 为 95.0353%，9 月为 94.3720%，10 月为 95.6985%。此前双小时辐射模型的相同三项结果分别为 95.0253%、94.4827%、95.5678%。逐日校正后，9 月的差距由 0.52 个百分点扩大到 0.63 个百分点，10 月提高了 0.13 个百分点。两次开发的测试日期相同。

## GEFCom 日本气象厅全球预报

京都大学的学术档案保留了日本气象厅当时发布的全球预报及每个文件的历史时间戳。采集器读取东澳 899 个半度格点，提取低、中、高云量及地面风、气温、湿度。每个文件逐项核对预报周期、有效时刻、格点位置和单位。预测读取前一日 12 UTC 周期，相邻的两个预报时效都需在起报前已存档，并给天气系统留出至少 6 小时发布窗口。训练期的光伏出力决定各站使用的五个格点。[京都大学档案](https://database.rish.kyoto-u.ac.jp/arch/jmadata/) · [日本气象厅全球模式](https://www.wis-jma.go.jp/cms/gsm/) · [实验登记](protocols/gefcom_japan_forecast.md)

~~~bash
python -m open_solar.jma --output "$WEATHER/JMA" --jobs 3
for phase in fit seal test official; do
  python -m open_solar.jma_model --phase "$phase" --data "$DATA" \
    --archive "$WEATHER/CFS/australia_cfs.npz" --airport "$WEATHER/METAR/australia_metar.csv" \
    --regional "$RUN/regional" --cfs "$RUN/cfs" --panel "$RUN/panel" \
    --panel-registration docs/protocols/gefcom_panel_metar.md --jma "$WEATHER/JMA/australia_jma.npz" \
    --registration docs/protocols/gefcom_japan_forecast.md --output "$RUN/jma"
done
python -m open_solar.contest_errors --data "$DATA" --before "$RUN/panel/official_rolling" \
  --after "$RUN/jma/official_rolling" --output "$RUN/contest_cloud_errors.csv"
~~~

实际取得 821 天共 4,105 份文件。15 个任务的小时短临 MAE / RMSE 为 97.35% / 94.07%，第 4 小时和日前的 RMSE 为 91.76% 和 91.36%。连续 15 个原赛月的对应 RMSE 为 94.20%、91.79%、91.44%。其中约 11.21% 的日前时点相较前一天同小时的实测功率变化至少达装机容量的 20%，贡献 50.33% 的日前平方误差。这项事后分组只用于分析预测误差。

## Stanford 湾区低云预报与屋顶晴天出力

机场实验读取旧金山、圣何塞、奥克兰和蒙特雷的原始低云预报。8,979 个独立发报时刻中，8,969 个具有可用报文。程序按发报、修订和有效期取值，逐点导出所用的最新报文时间。屋顶实验用 2017、2018 两年同一块电表的 70,064 个完整区间，按太阳方位和高度估计无厚云时屋顶能产生多少功率，再结合日前天气预测。两项实验均先在验证月份冻结选择。[美国国家气象局航空预报说明](https://aviationweather.gov/help/data/) · [机场原报文档案](https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?help=) · [Stanford 数据论文](https://www.sciencedirect.com/science/article/pii/S0038092X23002037)

| 冻结的日前方案 | 验证月平均 RMSE 准确率 | 9 月 | 10 月 | 测试月等权平均 |
|---|---:|---:|---:|---:|
| 逐小时辐射与偏差校正 | 95.4360% | 94.3720% | 95.6985% | 95.0353% |
| 机场低云，预报发布 20 分钟后可用 | 95.7447% | 93.4414% | 95.7105% | 94.5759% |
| 机场低云，固定上述权重，延迟 90 分钟 | 同上 | 93.4971% | 95.7049% | 94.6010% |
| 加入跨年屋顶曲面后，验证集仍选原模型 | 95.4360% | 94.3720% | 95.6985% | 95.0353% |

机场实验 20 分钟和 90 分钟两种设定分别覆盖 4,164 和 3,992 个实测评分点，分母均为 4,164。原模型 9 月有 17 个实测日，9 月 18 日一天占当月平方误差的 49.01%，整个 9 月的 09:00–15:59 占 85.98%。机场低云方案使 9 月的平方误差增加 35.81%，10 月下降 0.56%。这些比较复用了同一测试期。下列程序接续已训练的逐小时辐射模型与历年原始电表。[机场实验登记](protocols/skippd_bay_taf.md) · [屋顶实验登记](protocols/skippd_rooftop_envelope.md)

~~~bash
python -m open_solar.taf "$WEATHER/TAF"
stanford=(--data "$DATA" --weather "$WEATHER/GFS" --regional "$WEATHER/HRRR/stanford_hrrr.csv.gz"
  --flux "$WEATHER/HRRR_shortwave/stanford_shortwave.csv"
  --hourly "$WEATHER/hourly_shortwave/stanford_hourly_shortwave.csv"
  --incumbent "$RUN/regional/skippd_2019/d1" --previous "$RUN/shortwave/skippd_2019/d1"
  --calibrated "$RUN/hourly/skippd_2019/d1")
for phase in fit test delay; do
  python -m open_solar.taf_model --phase "$phase" "${stanford[@]}" --terminal "$WEATHER/TAF" \
    --registration docs/protocols/skippd_bay_taf.md --output "$RUN/taf"
done
for phase in fit test; do
  python -m open_solar.roof_model --phase "$phase" "${stanford[@]}" \
    --registration docs/protocols/skippd_rooftop_envelope.md --output "$RUN/roof"
done
python -m open_solar.stanford_errors --baseline "$RUN/hourly/skippd_2019/d1/test_predictions.csv.gz" \
  --additional "$RUN/taf/skippd_2019/d1/test_predictions.csv.gz" --output "$RUN/stanford_daily_errors.csv"
~~~

## Stanford 午夜可用的最新辐射预报

在当地 23:45 起报时，HRRR 除 00 UTC 的长时效预报外，还发布了更新的短时效预报。学校服务器实际取得 492 个周期、4,920 个逐小时辐射场，包含屋顶格点和附近 9×9 个格点。4 小时发布延迟下，其中 1,568 个实测评分点由短周期直接覆盖，1,979 个评分点可计算辐射修订量及其短时延伸。[NOAA HRRR 档案](https://registry.opendata.aws/noaa-hrrr-pds/) · [实验登记](protocols/skippd_latest_irradiance.md)

验证集选择了用岭回归校正日前辐射修订量的模型。验证平均 RMSE 准确率从 95.4360% 升至 95.4605%，测试从 95.0353% 降至 94.9657%。9 月为 94.2777%，10 月为 95.6538%。固定模型后将延迟延长到 6 小时，9 月和 10 月有真值的日期只有原 00 UTC 周期可用，逐点复现原结果。当前采用逐小时辐射与历史偏差校正。

~~~bash
python -m open_solar.recent_flux --output "$WEATHER/HRRR_recent" --jobs 6
for phase in fit test delay; do
  python -m open_solar.recent_model --phase "$phase" "${stanford[@]}" \
    --recent "$WEATHER/HRRR_recent/stanford_recent_shortwave.csv" \
    --registration docs/protocols/skippd_latest_irradiance.md --output "$RUN/recent"
done
~~~

## GEFCom 东澳卫星云图与短时云层移动

千叶大学保存了 MTSAT-2 的历史逐次扫描。采集器提取澳大利亚东部的红外亮温图，并保存每幅原图的校验值。2012 年 6 月、7 月和 2013 年 5 月的三个样本，用原始辐射定标值逐格比较，空间相关系数为 0.9941、0.9938 和 0.9979，平均绝对偏差分别为 1.83、1.88 和 1.51 K。每次扫描的时间由原始卫星头文件复核。档案缺少逐次接收时间，主实验设为标称扫描开始 90 分钟后可用，另以 180 分钟复核。[千叶大学卫星档案说明](https://www.cr.chiba-u.ac.jp/japanese/database-himawari.html) · [日本气象厅扫描和传输时序](https://www.data.jma.go.jp/mscweb/en/himawari89/himawari_cast/note/HimawariCast_dataset_20150624_en.pdf) · [实验登记](protocols/gefcom_satellite.md)

每站仅使用训练期配对电量与云图选择代理位置。程序用起报前两幅云图估计云层移动，加入当前位置、上游云场和短时外推特征。日前较远时效主要由数值天气预报提供信息。45 个任务与时域组合全部冻结后再导出测试。主测试与原赛各月分别逐点复现上一轮的日本气象厅模型，并从原始功率文件重新评分。

~~~bash
python -m open_solar.satellite --output "$WEATHER/MTSAT" --jobs 4
python -m open_solar.satellite_check --cache "$WEATHER/MTSAT" --folder "$WEATHER/MTSAT_reference" --verify-inventory
python -m open_solar.cloud_motion --source "$WEATHER/MTSAT/australia_ir1.npz" \
  --output "$WEATHER/MTSAT/australia_motion.npz"
for phase in fit seal test official delay; do
  python -m open_solar.satellite_model --phase "$phase" --data "$DATA" \
    --archive "$WEATHER/CFS/australia_cfs.npz" --airport "$WEATHER/METAR/australia_metar.csv" \
    --regional "$RUN/regional" --cfs "$RUN/cfs" --panel "$RUN/panel" \
    --panel-registration docs/protocols/gefcom_panel_metar.md --jma "$WEATHER/JMA/australia_jma.npz" \
    --prior-jma "$RUN/jma" --jma-registration docs/protocols/gefcom_japan_forecast.md \
    --motion "$WEATHER/MTSAT/australia_motion.npz" --raw-images "$WEATHER/MTSAT/australia_ir1.npz" \
    --registration docs/protocols/gefcom_satellite.md --output "$RUN/satellite"
done
python -m open_solar.contest_errors --before "$RUN/jma/official_rolling" --after "$RUN/satellite/official_rolling" \
  --data "$DATA" --output "$RUN/contest_ir_errors.csv"
~~~

共取得 823 天的 14,783 幅扫描，计划 14,814 幅。每幅原图都重新校验了 SHA-256，另从 41 幅原图重算裁剪，像元值完全一致。机场观测沿用独立的 60 分钟延迟。每次测试均先复现上一轮的逐点预测，再用原始功率计分。

| GEFCom RMSE 准确率 | 原日本预报模型，15 个任务均值 | 加入卫星，15 个任务均值 | 卫星延迟 180 分钟 | 加入卫星，15 个不重叠原赛月 |
|---|---:|---:|---:|---:|
| 1 小时 | 94.0720% | 94.0842% | 94.0753% | 94.2168% |
| 第 4 小时 | 91.7614% | 91.8340% | 91.8085% | 91.8765% |
| 日前 D+1 | 91.3632% | 91.4787% | 91.4757% | 91.5449% |

主实验 1 小时 MAE 准确率为 97.3408%。在原赛月中，日前大幅变动时点的分组 RMSE 由装机容量的 18.36% 降至 18.10%。这些时点占 11.21%，仍贡献了 50.09% 的平方误差。15 个原赛月中，第 4 小时和日前各有 0 个月通过 95% 门槛。[逐站逐月结果](results/GEFCom原赛逐站逐月.csv) · [按出力变化幅度配对的误差](results/GEFCom卫星逐月波动误差.csv)

用连续三个原赛月为一组做 5,000 次配对重采样，卫星相对日本预报的第 4 小时平均增幅为 0.089 个百分点，95% 区间为 0.045 至 0.128。日前增幅为 0.104，区间为 0.080 至 0.126。Stanford 在每个有观测的月份内按连续三个当地日重新抽样，原模型日前分数的 95% 区间为 93.81% 至 96.42%。区间仅描述这些已观测日期。[配对复算](results/预测差异配对区间.csv) · [验收汇总](results/验收汇总.csv)

~~~bash
python -m open_solar.score_uncertainty \
  --stanford-old "$RUN/hourly/skippd_2019/d1/test_predictions.csv.gz" \
  --stanford-new "$RUN/recent/skippd_2019/d1/test_predictions.csv.gz" \
  --gefcom-old "$RUN/jma/official_rolling" --gefcom-new "$RUN/satellite/official_rolling" \
  --stanford-labels '逐小时辐射与历史偏差校正' '午夜最新短程辐射' \
  --gefcom-labels '日本气象厅业务预报' '卫星云图与日本预报' --output "$RUN/paired_intervals.csv"
~~~

## GEFCom 第 7 页的历史窗口

三站功率共同进入一组一维卷积，每次起报的历史长度分别固定为 24、48、240 小时。各预测时效共用起报前的信息。过去 240 小时的模型训练时直接输出次日 24 个小时，并按同一组起报输入导出后续 48 个小时。每次日前预测同时保留第 7 页的 24 行和第 2 页小时版本的 72 行。学校服务器使用 PyTorch 2.11.0、CUDA 12.8 和一张 H20。所有 45 个模型先按验证段冻结。用相同的起报逐条核对两组模型的实测、时效和覆盖。[预登记](protocols/gefcom_sequence.md)

| RMSE 准确率 | 原测试 15 个任务 | 原赛 15 个独立月份 | 前轮卫星模型原赛 15 个月 |
|---|---:|---:|---:|
| 1 小时 | 93.8116% | 93.8912% | 94.2168% |
| 第 4 小时 | 91.2852% | 91.3253% | 91.8765% |
| 日前 | 90.7006% | 90.8246% | 91.5449% |

严格窗口模型的 1 小时 MAE 准确率在主测试是 97.0190%，在原赛月是 97.0802%。用于后续优化的对照仍采用前轮卫星模型。[验收汇总](results/验收汇总.csv)

~~~bash
for phase in fit seal test official; do
  python -m open_solar.sequence --phase "$phase" --device cuda --data "$DATA" \
    --archive "$WEATHER/CFS/australia_cfs.npz" --jma "$WEATHER/JMA/australia_jma.npz" \
    --registration docs/protocols/gefcom_sequence.md --reference "$RUN/satellite" --output "$RUN/sequence"
done
~~~

## Stanford 三个邻近机场的数值天气预报

下载 Palo Alto、Moffett 和 San José 的历史业务预报。三个机场均有 NAM、GFS 的站点指导预报，Moffett 和 San José 另有 National Blend 的短程预报。全时段共用到 484,306 条有效时间记录，San José 有 34 条重复且内容冲突的记录被剔除。51 份下载原件和生成的数组在三台学校服务器都完成了校验。预报插值仅在同一起报周期内进行，两个端点相隔最多 3 小时。2017、2018 年共有 70,064 个具有完整电表实测的训练点，2019 年训练段另有 20,256 个。冻结后的验证选择是按 75% 和 25% 混合的物理修正和误差回归。实测测试的 4,164 个 15 分钟点全部可匹配八个站点与数值模式组合。[方法登记](protocols/skippd_station_guidance.md) · [IEM 预报档案](https://mesonet.agron.iastate.edu/mos/) · [NWS GFS MOS](https://www.weather.gov/lzk/mosdata.htm?myMOS=MAVAID) · [NWS NBM 云量定义](https://vlab.noaa.gov/web/mdl/nbm-textcard-v3.1)

| 日前 RMSE 准确率 | 2019 年 9 月测试段 | 2019 年 10 月测试段 | 有实测月份均值 |
|---|---:|---:|---:|
| 逐小时辐射与偏差校正 | 94.3720% | 95.6985% | 95.0353% |
| 邻站天气预报，预留 6 小时 | 94.0722% | 95.7877% | 94.9299% |

将预报发布延迟增至 12 小时后，邻站模型的月均值为 95.0029%。主实验仍用预登记的 6 小时，实测最短周期年龄为 6 小时 45 分钟。9 月 18 日，Palo Alto 机场从当地 9 时到 15 时的八份有效云况报告均有 BKN 云层，云幂高为 2,300 至 2,500 英尺。当日原模型的平方误差为 2,280.02 kW²，邻站模型降到 1,783.91 kW²，减少 21.76%。当天 13 时实测小时平均为 5.25 kW，两者分别预测 17.64 和 17.55 kW。当日之后公布的机场实况仅用于误差复核。[逐月成绩](results/Stanford日前逐月.csv) · [IEM 机场实况](https://mesonet.agron.iastate.edu/request/download.phtml)

~~~bash
python -m open_solar.mos_fetch --output "$WEATHER/MOS"
python -m open_solar.mos --folder "$WEATHER/MOS"
for phase in fit test delay; do
  python -m open_solar.mos_model --phase "$phase" --data "$DATA" --weather "$WEATHER/GFS" \
    --regional "$WEATHER/HRRR_2019/stanford_hrrr.csv.gz" --flux "$WEATHER/HRRR_shortwave/stanford_shortwave.csv" \
    --hourly "$WEATHER/HRRR_hourly/stanford_hourly_shortwave.csv" --incumbent "$RUN/regional/skippd_2019/d1" \
    --previous "$RUN/shortwave/skippd_2019/d1" --calibrated "$RUN/hourly/skippd_2019/d1" \
    --guidance "$WEATHER/MOS" --registration docs/protocols/skippd_station_guidance.md --output "$RUN/mos"
done
~~~

## Stanford 前一晚的天气讨论和历年同类云况

旧金山湾区预报办公室的 AFDMTR 原始档案含 9,392 份预报员讨论，其中 8,992 份的发报时间、报文版本和可用正文通过核对。每个起报只选已发出至少半小时的最近一份报文。模型从历年讨论和电表中学习云层、海洋层和降雨描述与六个白昼时段出力的关系。所有 4,164 个有实测的首日评分点都匹配到前一晚的讨论，最短发报间隔为 35 分钟。验证选出的权重为原辐射模型 75%、联合文本与天气的模型 25%。另一个对照方法用 56,060 个较早的 15 分钟观测拟合天气条件下的功率分位数，在 2018 年剩余的 14,004 个观测上校准边界。[天气讨论登记](protocols/skippd_regional_discussion.md) · [历史分位数登记](protocols/skippd_cloud_bounds.md) · [NWS 文本档案接口](https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?help=)

| 日前 RMSE 准确率 | 9 月，17 个实测日 | 10 月，27 个实测日 | 有实测月份均值 |
|---|---:|---:|---:|
| 逐小时辐射与偏差校正 | 94.3720% | 95.6985% | 95.0353% |
| 历史同类云况的功率分位数约束 | 93.5131% | 95.7537% | 94.6334% |
| 前一晚天气讨论与数值预报 | 94.3412% | 95.7973% | 95.0692% |

天气讨论的月均提升为 0.0340 个百分点，按连续三个当地日做 5,000 次配对重采样，95% 区间为 −0.0922 至 0.1707 个百分点。将讨论延迟改为两小时，月均为 95.0687%。9 月的逐月门槛仍差 0.659 个百分点。11 月、12 月原表缺测。15 分钟和第 4 小时的两个月成绩均已逐月通过，第 4 小时的 9 月成绩为 95.0061%。[逐月成绩](results/Stanford日前逐月.csv) · [配对重采样](results/天气讨论与直接预测配对区间.csv)

用上一节相同的 Stanford 输入路径与前序冻结模型运行以下两个模块。天气讨论路径与注册文件按模型分别传入。

~~~bash
python -m open_solar.discussion --output "$WEATHER/AFD"
stanford_wx=(--data "$DATA" --weather "$WEATHER/GFS" --regional "$WEATHER/HRRR_2019/stanford_hrrr.csv.gz"
  --flux "$WEATHER/HRRR_shortwave/stanford_shortwave.csv" --hourly "$WEATHER/HRRR_hourly/stanford_hourly_shortwave.csv"
  --incumbent "$RUN/regional/skippd_2019/d1" --previous "$RUN/shortwave/skippd_2019/d1"
  --calibrated "$RUN/hourly/skippd_2019/d1" --guidance "$WEATHER/MOS")
for phase in fit test delay; do
  python -m open_solar.cloud_bounds --phase "$phase" "${stanford_wx[@]}" \
    --registration docs/protocols/skippd_cloud_bounds.md --output "$RUN/bounds"
  python -m open_solar.discussion_model --phase "$phase" "${stanford_wx[@]}" --discussions "$WEATHER/AFD" \
    --registration docs/protocols/skippd_regional_discussion.md --output "$RUN/discussion"
done
~~~

## GEFCom 东澳两部雷达的逐次回波面积

澳大利亚气象局的 AURA 档案提供独立体扫的回波面积。Captains Flat 和 Yarrawonga 共 1,591 份日文件，包括 151,574 和 110,351 次有时间戳的有效扫描。模型只使用起报前已经完成并预留传输时间的扫描行。两站各抽 10 个不同时期的原始 HDF5 检查雷达标识和第二仰角结束时间，最晚比文件名的标称时刻迟 44 秒。主实验预留 20 分钟扫描、30 分钟传输。档案缺少逐次接收日志。训练以原卫星预测为对照，固定全部 45 个模型后，在两套日期上逐点核对前轮预测，再从原始电表打分。[方法登记](protocols/gefcom_radar_area.md) · [AURA 数据集](https://doi.org/10.25914/508x-9a12) · [官方逐体扫字段说明](https://thredds.nci.org.au/thredds/fileServer/licenses/rq0_level1_readme.pdf)

| RMSE 准确率 | 15 个任务的 30% 测试段 | 15 个不重叠原赛月 | 原卫星模型，原赛月 | 原赛月增幅 |
|---|---:|---:|---:|---:|
| 1 小时 | 94.1025% | 94.2328% | 94.2168% | +0.0161 |
| 第 4 小时 | 91.8787% | 91.9158% | 91.8765% | +0.0392 |
| 日前 | 91.5097% | 91.5693% | 91.5449% | +0.0244 |

主测试的 1 小时 MAE 准确率为 97.3379%，原赛月是 97.4275%。15 个原赛月的第 4 小时和日前均有 0 个月达到 95%。日前增幅的三个月分块重采样 95% 区间为 0.0040 至 0.0456 个百分点。延长雷达传输假设到 60 分钟，主测试的三个 RMSE 准确率分别为 94.0993%、91.8797% 和 91.5111%。[分站逐月结果](results/GEFCom原赛逐站逐月.csv) · [配对区间](results/天气讨论与雷达面积配对区间.csv) · [波动时段误差](results/GEFCom雷达面积逐月波动误差.csv)

~~~bash
python -m pip install h5py==3.12.1
python -m open_solar.radar_area --output "$WEATHER/AURA_area"
gefcom_radar=(--data "$DATA" --archive "$WEATHER/CFS/australia_cfs.npz" --airport "$WEATHER/METAR/australia_metar.csv"
  --regional "$RUN/regional" --cfs "$RUN/cfs" --panel "$RUN/panel" --panel-registration docs/protocols/gefcom_panel_metar.md
  --jma "$WEATHER/JMA/australia_jma.npz" --prior-jma "$RUN/jma" --jma-registration docs/protocols/gefcom_japan_forecast.md
  --motion "$WEATHER/MTSAT/australia_motion.npz" --raw-images "$WEATHER/MTSAT/australia_ir1.npz"
  --previous-sat "$RUN/satellite" --sat-registration docs/protocols/gefcom_satellite.md)
for phase in fit seal test official delay; do
  python -m open_solar.radar_model --phase "$phase" "${gefcom_radar[@]}" --source-kind area \
    --echo "$WEATHER/AURA_area/echo_area.npz" --provenance "$WEATHER/AURA_area/source.json" \
    --registration docs/protocols/gefcom_radar_area.md --output "$RUN/radar_area"
done
~~~

## 当地零点和竞赛时钟的日前复核

GEFCom 发布的是 UTC 时间戳，竞赛论文保留了场站的精确地点。沿用训练段中东澳天气代理的位置，另以 Australia/Sydney 的当地时间检查部署情景，包含夏令时转换。每次起报都是首日当地零点前一小时，输出接下来 72 个真实小时，评分前 24 个。两次重放使用相同的已冻结模型和电表。每个任务先逐点复现 UTC 版预测，再改变起报和目标时刻。两种时钟下可取得的天气预报和实际评分日期随之改变。[实验登记](protocols/gefcom_civil_day.md) · [竞赛论文](https://robjhyndman.com/papers/gefcom2014.pdf)

| 日前 RMSE 准确率 | 15 个任务的测试段 | 15 个原赛月 | 原赛首日天气覆盖 |
|---|---:|---:|---|
| UTC 次日零点 | 91.5097% | 91.5693% | 原卫星与双雷达模型 |
| 东澳当地次日零点 | 89.2428% | 89.3068% | 日本预报 13,776 / 31,752 小时，CFS 13,650 / 31,752 小时，雷达 31,752 / 31,752 小时 |

当地时钟下，原日本 12 UTC 天气预报仅覆盖原赛首日实测点的 43.39%。主测试的相应覆盖为 81,672 / 186,408。分别保留了每个任务的原始真值摘要、预报时刻和天气覆盖。[月度成绩](results/GEFCom原赛逐站逐月.csv)

~~~bash
civil=(--data "$DATA" --archive "$WEATHER/CFS/australia_cfs.npz" --airport "$WEATHER/METAR/australia_metar.csv"
  --regional "$RUN/regional" --cfs "$RUN/cfs" --panel "$RUN/panel" --panel-registration docs/protocols/gefcom_panel_metar.md
  --jma "$WEATHER/JMA/australia_jma.npz" --prior-jma "$RUN/jma" --jma-registration docs/protocols/gefcom_japan_forecast.md
  --motion "$WEATHER/MTSAT/australia_motion.npz" --raw-images "$WEATHER/MTSAT/australia_ir1.npz"
  --previous-sat "$RUN/satellite" --area "$RUN/radar_area" --area-registration docs/protocols/gefcom_radar_area.md
  --echo "$WEATHER/AURA_area/echo_area.npz" --provenance "$WEATHER/AURA_area/source.json")
python -m open_solar.civil_day "${civil[@]}" --registration docs/protocols/gefcom_civil_day.md --output "$RUN/civil"
~~~

## 东澳当地日前补充天气周期后的结果

在当地零点前一小时起报时，使用京都大学保存的每日 00、12 UTC 日本气象厅业务预报。档案覆盖 824 天、1,648 个周期。00 UTC 的 F12 至 F84 和 12 UTC 的 F12 至 F54 各档均有 824 份，00 UTC 的 F90 在这段历史中没有文件。源文件同时满足其历史归档时间和模式起报后 6 小时的条件。在 5 份完整 GRIB 中用 ecCodes 独立解码全部 899 个代理区格点、7 个变量，最大数值差为 0.00001526。[预登记](protocols/gefcom_civil_weather.md) · [业务预报原档](https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/)

| 当地零点日前 RMSE 准确率 | 原模型重放 | 补充预报并按当地时钟训练 | 原模型首日覆盖 | 补充后首日覆盖 |
|---|---:|---:|---:|---:|
| 15 个任务的 30% 测试段 | 89.2428% | 91.1975% | 81,672 / 186,408 | 186,408 / 186,408 |
| 15 个不重叠原赛月 | 89.3068% | 91.1785% | 13,776 / 31,752 | 31,752 / 31,752 |

15 个原赛月逐月都有改善，增幅从 0.598 到 3.208 个百分点。平均提升 1.8717 个百分点，三个月连续分块的配对 95% 区间为 1.5456 到 2.1550 个百分点。新模型的首日评分点均使用前一日的 00 UTC 周期。15 个月仍均低于 95% 门槛。[按月结果](results/GEFCom原赛逐站逐月.csv) · [配对区间](results/扩展天气与逐点云况配对区间.csv)

~~~bash
python -m open_solar.jma_cycles --previous "$WEATHER/JMA/australia_jma.npz" --output "$WEATHER/JMA_cycles"
python -m open_solar.jma_cycle_check --folder "$WEATHER/JMA_cycles"
for phase in fit seal test official; do
  python -m open_solar.civil_weather_model "${civil[@]}" --phase "$phase" --previous-civil "$RUN/civil" \
    --civil-registration docs/protocols/gefcom_civil_day.md --new-weather "$WEATHER/JMA_cycles/australia_jma_cycles.npz" \
    --new-source "$WEATHER/JMA_cycles/source.json" --registration docs/protocols/gefcom_civil_weather.md --output "$RUN/civil_weather"
done
~~~

## Stanford 逐点云况及电站额定容量

美国国家气象局旧金山湾区办公室的 6,855 份原始逐点预报中，有 6,677 个时刻通过发报时钟和内容校核。选用 Moffett Field、圣何塞机场、旧金山机场的三小时云量、气温、露点和湿度，对照纸面矩阵复算了 5 个日期的 45 个云量值。用 2017、2018 及 2019 训练段共 90,308 个有云况预报的实测点建模。验证选定纯云量物理修正，按原有 30.0 kW 计算时，验证段月均 95.6080%，测试段月均 94.6737%。测试的 4,164 个首日点均有对应预报，最短发报间隔为 164 分钟，保留 30 分钟或 90 分钟传输时间得到相同的测试预测。[预登记](protocols/skippd_point_matrix.md) · [NWS 逐点预报说明](https://www.weather.gov/media/notification/dir/PFM_Specifications.pdf)

数据论文第 5 页给出屋顶电站的额定装机容量 **30.1 kW-DC**。原训练与历轮比较使用 30.0 kW。将两个容量分别代入同一批已发出的 kW 预测，从原始分钟电表重新生成评分真值，两种口径的结果同时保存在表中。按 30.1 kW 评分，15 分钟和第 4 小时在 9、10 月均达标。天气讨论模型的日前成绩为 9 月 94.3600%、10 月 95.8112%、两个月平均 95.0856%。逐点云况模型对应为 93.9010%、95.4817%、94.6914%。[作者论文，第 5 页](https://arxiv.org/pdf/2207.00913) · [按装机容量逐月复核](results/Stanford按额定容量逐月.csv) · [按装机容量汇总](results/Stanford按额定容量汇总.csv)

~~~bash
python -m open_solar.point_matrix --folder "$WEATHER/PFM"
python -m open_solar.point_matrix_check --folder "$WEATHER/PFM" --output "$RUN/point_original_checks.json"
for phase in fit test delay; do
  python -m open_solar.point_model "${stanford_wx[@]}" --phase "$phase" --points "$WEATHER/PFM" --discussions "$WEATHER/AFD" \
    --discussion-fit "$RUN/discussion/skippd_2019/d1" --discussion-registration docs/protocols/skippd_regional_discussion.md \
    --registration docs/protocols/skippd_point_matrix.md --output "$RUN/point"
done
python -m open_solar.nameplate --root "$DELIVERY" --meter "$DATA/skippd/raw_pv/2019_pv_raw.csv" --output "$RUN/nameplate"
~~~

逐点云况命令的 `stanford_wx` 参数采用「Stanford 前一晚的天气讨论和历年同类云况」一节的 Stanford 路径。容量复核的 `DELIVERY` 指包含 `selection_calendar.json` 与 `evidence` 的交付目录。

## GEFCom 每六小时更新一次天气的结果

日本气象厅在 824 天内发布了 3,296 个天气预报周期。对同一目标时刻，模型同时读取起报时已发布的最新版本和 6 小时前可以取得的版本，以云量变化修正出力。每份预报均检查历史归档时间，并从模式初始化时起预留 6 小时。另用 ecCodes 独立解码 4 份完整原始 GRIB，在每份文件的 899 个格点、7 个字段上比对，最大数值差为 0.00001526。60 组模型均在测试前用验证段选定。[预登记](protocols/gefcom_sixhour_cycle.md) · [日本气象厅原始预报档案](https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/)

| RMSE 准确率 | 新模型在任务测试段的均值 | 上一轮的 15 个原赛月 | 新模型的 15 个原赛月 | 同月配对差值的 95% 区间，百分点 |
|---|---:|---:|---:|---:|
| 1 小时 | 94.0964% | 94.2328% | 94.2230% | −0.0195 至 −0.0023 |
| 第 4 小时 | 91.9016% | 91.9158% | 91.9415% | +0.0003 至 +0.0613 |
| UTC 日前 | 91.5217% | 91.5693% | 91.5753% | −0.0123 至 +0.0232 |
| 东澳当地零点日前 | 91.2695% | 91.1785% | 91.2774% | +0.0523 至 +0.1610 |

当地日前的 31,752 个实测小时均取得更近的 06 UTC 周期，前轮对应 00 UTC。15 个原赛月中有 12 个月改善。第 4 小时与两种日前起报口径各有 0 个月达到 95%。UTC 日前功率比前一天同时刻变化至少 20% 容量的样本占 11.21%，仍贡献 49.37% 的平方误差。[UTC 配对区间](results/GEFCom六小时UTC配对区间.csv) · [当地配对区间](results/GEFCom六小时当地配对区间.csv) · [波动时段误差](results/GEFCom六小时更新波动误差.csv)

下列命令沿用前文 `civil` 中的场站、天气和上游模型路径。

~~~bash
python -m open_solar.sixhour_weather --previous "$WEATHER/JMA_cycles" --folder "$WEATHER/JMA_operational"
python -m open_solar.jma_cycle_check --folder "$WEATHER/JMA_operational" --four
cycle_inputs=("${civil[@]/#--provenance/--area-source}")
for phase in fit seal test official; do
  python -m open_solar.operational_model "${cycle_inputs[@]}" --phase "$phase" \
    --two-fit "$RUN/civil_weather" --two-weather "$WEATHER/JMA_cycles/australia_jma_cycles.npz" \
    --two-source "$WEATHER/JMA_cycles/source.json" --two-registration docs/protocols/gefcom_civil_weather.md \
    --four-weather "$WEATHER/JMA_operational/australia_six_hourly.npz" --four-source "$WEATHER/JMA_operational/source.json" \
    --registration docs/protocols/gefcom_sixhour_cycle.md --output "$RUN/operational"
done
~~~

东澳夏令时每次转换会使当地一天变成 23 或 25 小时。保持 72 小时整段预测不变，另按当地零点到次日零点评分，两个秋季转换分别补进 3 个站的深夜小时，春季转换剔除 3 个重复实测时刻。原固定 24 小时口径共 31,752 个有实测的预测点，按当地日为 31,755 点，15 个月平均准确率分别为 91.27745% 和 91.27792%。[按站按月核查](results/东澳夏令时两种首日窗口.csv)

## Stanford 海岸、屋顶和内陆的日前云况与辐射

从 2018 年 8 月至 2019 年 12 月的 1,036 个 NOAA HRRR 周期提取七个地点的低云、总云量、边界层高度、云幂高及风。20,590 份原始地面向下短波 GRIB 提供当地日间辐射，取最近格点和周围 3 × 3 均值。抽取 168 个云况或风场数值从原始 GRIB 独立核对，并和上一轮归档的 7,665 个屋顶辐射值逐小时比较，最大差异为 0.000025 W/m²。[实验登记](protocols/skippd_coastal_cloud.md) · [HRRR 业务预报原档](https://registry.opendata.aws/noaa-hrrr-pds/)

验证段选择将七地区域辐射修正和前一晚预报员讨论各占一半。4,164 个有实测的测试点均有区域预报，其中 3,284 点有区域短波辐射，最短模式年龄为 6 小时 45 分钟。按 30.1 kW 评分，9 月 94.3687%，10 月 95.8431%，月均 95.1059%。将天气发布延迟从 4 小时改为 6 小时，输出相同。较讨论模型的月均增幅为 0.0203 个百分点，连续三天分块的 95% 区间是 −0.0751 至 +0.0730。[各月精度](results/Stanford按额定容量逐月.csv) · [配对区间](results/Stanford海岸到内陆配对区间.csv)

9 月的 1,632 个实测点评分 RMSE 为 1.6950 kW，95% 门槛对应 1.5050 kW。9 月 18 日占当月平方误差的 46.97%。GEFCom 以每个站每个月分别计算，第 4 小时、UTC 日前和当地日前要达到 95%，所需平方误差降幅的站月中位数分别为 60.66%、65.06% 和 65.89%。[逐站逐月误差缺口](results/逐站逐月达标还需降低的误差.csv)

~~~bash
python -m open_solar.coastal_weather --folder "$WEATHER/HRRR_coastal"
python -m open_solar.coastal_flux --folder "$WEATHER/HRRR_coastal_flux" --hourly "$WEATHER/HRRR_hourly/stanford_hourly_shortwave.csv"
python -m open_solar.coastal_check --folder "$WEATHER/HRRR_coastal" --output "$RUN/native_cloud_checks.json"
for phase in fit test delay; do
  python -m open_solar.coastal_model "${stanford_wx[@]}" --phase "$phase" --discussions "$WEATHER/AFD" \
    --discussion-fit "$RUN/discussion/skippd_2019/d1" --discussion-registration docs/protocols/skippd_regional_discussion.md \
    --coastal "$WEATHER/HRRR_coastal" --native-flux "$WEATHER/HRRR_coastal_flux" \
    --registration docs/protocols/skippd_coastal_cloud.md --output "$RUN/coastal"
done
python -m open_solar.threshold_gap --root "$DELIVERY" --output threshold_gap.csv --local-midnight-output local_day_windows.csv
~~~

## GEFCom 原赛电站天气的发布时间

比赛组织者提供了三个电站精确位置的欧洲中期天气预报，按竞赛约定每日 00:00 发布，仅覆盖接下来的 24 个小时。火花奖日前回测设在前一日结束前起报。新对照固定目标时刻、训练截止、电表真值、天气变量和候选方法，仅改变可取得的原赛天气版本。预测输入只包含天气和从训练期固定的太阳几何、晴空出力。分别在每个任务的验证段选定两组模型，30 组全部固定后回放。[原赛说明，第 7.1 节](https://robjhyndman.com/papers/gefcom2014.pdf) · [方法登记](protocols/gefcom_station_weather_clock.md)

| 评估日期 | 前一日 23:00 UTC，沿用旧的原赛站点天气 | 当天 00:00 UTC，按竞赛约定取得新站点天气 |
|---|---:|---:|
| 各任务 30% 测试段，日前 RMSE 准确率 | 88.4097% | 92.0371% |
| 15 个不重叠原赛月，日前 RMSE 准确率 | 88.5120% | 92.2157% |

15 个原赛月全部改善，平均相差 **3.7037 个百分点**，连续三个月分块的 95% 区间为 3.0616 至 4.3073。原赛当日新天气方案有 0/15 个月达到 95%，其 MAE 准确率为 96.3307%。这组对照衡量原赛天气的发布时间对结果的影响。前一日可发布的综合预测仍按六小时更新模型独立计分。逐点已核对同一真实功率、目标时段、训练截止和两个原赛气象变量。[站月对照](results/GEFCom原赛天气发布时间对照.csv) · [配对区间](results/GEFCom原赛天气发布时间配对区间.csv)

~~~bash
for phase in fit seal test official; do
  python -m open_solar.contest_clock --phase "$phase" --data "$DATA" \
    --registration docs/protocols/gefcom_station_weather_clock.md --output "$RUN/station_clock"
done
python -m open_solar.contest_clock_pair --run "$RUN/station_clock" --output "$RUN/station_clock_paired_outputs.json"
~~~

文首的逐月图可从随库发布的两张成绩表重新绘制。环境需安装 Matplotlib 和 NumPy。程序会使用系统已安装的中文字体，指定其他字体时可加 `--font`。

~~~bash
python -m open_solar.plot_months --tables docs/results --output monthly_solar_scores.png
~~~

## Stanford 屋顶网格的人工订正云量预报

美国国家气象局的 NDFD 保存了预报员发布的分区域网格云量。2018 年 8 月至 2019 年 12 月共核查 518 天，其中 462 天在选定的起报窗口有有效原报文，1,247 份原报文共提供 28,190 幅带时刻的云量场。屋顶对应的最近格点距离 2.07 公里。读取时按原报文标记处理相邻行相反的扫描次序。用 NOAA 独立提供的点序列核对 5 份原报文、7 个地点和 812 个云量值，最大差异为 0.000003 个百分点。2018 年 9 月 1 日的目录没有起报前合格报文，抽查采用当月最近的 9 月 2 日。[方法登记](protocols/skippd_ndfd_roof.md) · [NOAA 原始数据](https://www.ncei.noaa.gov/products/weather-climate-models/national-digital-forecast-database) · [GRIB2 扫描次序](https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table3-4.shtml)

验证段选出用网格云量修正区域辐射的物理模型，在原 30.0 kW 口径下月均 RMSE 准确率为 95.6465%，最低验证月为 95.2997%。测试段的 4,164 个首日实测点全部有起报前的云量预报。按数据论文的 30.1 kW-DC 容量评分如下。

| 日前 RMSE 准确率 | 9 月，17 个实测日 | 10 月，27 个实测日 | 两个月等权均值 |
|---|---:|---:|---:|
| 七地辐射和前夜天气讨论 | 94.3687% | 95.8431% | 95.1059% |
| 屋顶周边七地的数字网格云量修正 | 93.9005% | 95.6396% | 94.7701% |

网格云量方案较上一轮低 0.3359 个百分点，按连续三天分块得到的差值 95% 区间为 −0.7158 至 +0.2211。将预报送达时间从 30 分钟延长至 90 分钟，9 月和 10 月分别仍为 93.9005% 和 95.6396%。按 PPT 的 30.0 kW 复算分别为 93.8802% 和 95.6251%。当前日前方案继续采用七地辐射和前夜天气讨论。[逐月原表](results/Stanford按额定容量逐月.csv) · [配对区间](results/Stanford屋顶网格天气配对区间.csv)

9 月 18 日当地 11:00 至 15:00，原报文给屋顶格点的平均云量为 37.42%。这 16 个区间实测平均出力 7.84 kW，七地辐射方案预测 16.34 kW，加入网格云量修正后预测 18.36 kW。当天增加的 712.72 kW² 占 9 月净增平方误差的 87.76%。这项逐日复核使用已经发出的预测与原始电表。[44 个实测日的明细](results/Stanford屋顶网格逐日误差.csv)

下列命令使用前文的 `stanford_wx` 参数，包括原始功率、历史天气和已冻结的逐小时预测路径。

~~~bash
python -m pip install eccodes
python -m open_solar.ndfd --folder "$WEATHER/NDFD"
python -m open_solar.ndfd_check --folder "$WEATHER/NDFD" --evidence "$RUN/ndfd_native_checks"
for phase in fit test delay; do
  python -m open_solar.ndfd_model "${stanford_wx[@]}" --phase "$phase" \
    --discussions "$WEATHER/AFD" --discussion-fit "$RUN/discussion/skippd_2019/d1" \
    --discussion-registration docs/protocols/skippd_regional_discussion.md \
    --coastal "$WEATHER/HRRR_coastal" --native-flux "$WEATHER/HRRR_coastal_flux" \
    --coastal-fit "$RUN/coastal/skippd_2019/d1" --coastal-registration docs/protocols/skippd_coastal_cloud.md \
    --ndfd "$WEATHER/NDFD" --registration docs/protocols/skippd_ndfd_roof.md --output "$RUN/ndfd"
done
python -m open_solar.ndfd_errors --root "$DELIVERY" --output stanford_daily_errors.csv
~~~

## GEFCom 原始半小时雷达回波

从澳大利亚气象局 Captains Flat 的单次扫描中，读取第二仰角的水平反射率，分别计算 20–70 公里和 70–140 公里环带的回波面积。模型区分四个方向、两种反射率门槛和过去一至三小时的变化。起报时仅取已经结束至少 30 分钟的扫描，另用 60 分钟延迟回放。用训练段确定的东澳代理区域对应三座匿名电站。[方法登记](protocols/gefcom_radar.md) · [澳大利亚气象局 AURA 原始数据](https://doi.org/10.25914/508x-9a12)

2012 年 3 月 30 日至 2014 年 6 月 30 日共 823 天，官方目录有 814 份日档案。最终取得 38,623 次符合条件的扫描，占原定半小时时刻的 97.77%。逐份检查 814 份本地归档，另从 27 份原始扫描重新计算环带回波面积，数值完全一致。6 月 30 日还对照了完整 297,372,143 字节的官方压缩包，48 份 HDF5 与断点续传取得的扫描逐字节相同，重算的 960 个面积数值全部吻合。

| 15 个不重叠原赛月，RMSE 准确率 | 原始雷达回波 | 较原卫星方案的差值，百分点 | 较六小时更新天气的差值，百分点 |
|---|---:|---:|---:|
| 1 小时 | 94.2303% | +0.0135 | +0.0072 |
| 第 4 小时 | 91.8946% | +0.0181 | −0.0469 |
| UTC 日前 | 91.5582% | +0.0133 | −0.0172 |

45 个任务与时域组合均在验证段固定。第 4 小时在 32,697 个实测点中有 31,722 点可配对近期雷达，日前为 32,832 中的 31,968 点。与原卫星模型的差值区间在上述三个时域都跨过零。与六小时天气预报比较，第 4 小时的差值 95% 区间为 −0.0791 至 −0.0184 个百分点。日前波动至少 20% 容量的时点占 11.21%，贡献 49.82% 的平方误差。当前继续采用六小时业务天气作为第 4 小时及日前的对照。两项在原始雷达模型中各有 0/15 个月达到 95%。[逐站逐月表](results/GEFCom原赛逐站逐月.csv) · [对照原卫星模型](results/GEFCom原始雷达配对区间.csv) · [对照六小时业务天气](results/GEFCom原始雷达与六小时天气对照.csv) · [逐组波动误差](results/GEFCom原始雷达波动误差.csv)

沿用双雷达逐扫描面积一节的 `gefcom_radar` 参数，从原始档案重建天气并训练各任务的模型。

~~~bash
python -m open_solar.radar_subset --folder "$WEATHER/AURA"
python -m open_solar.radar_check --archive "$WEATHER/AURA" --output "$RUN/native_radar_checks.json"
for phase in fit seal test official delay; do
  python -m open_solar.radar_model "${gefcom_radar[@]}" --phase "$phase" --source-kind polar \
    --echo "$WEATHER/AURA/canberra_echo.npz" --provenance "$WEATHER/AURA/source.json" \
    --registration docs/protocols/gefcom_radar.md --output "$RUN/radar"
done
~~~

下载连接中断时，可指定缺少的日期，按已经收到的字节续传。程序保存每份扫描所在的原始字节范围，按 ZIP 目录记录的长度和 CRC 验证每份 HDF5 扫描，再交给同一个回波提取程序。以下为补齐 2014 年 6 月的示例。

~~~bash
python -m open_solar.radar_download_cache --archive "$WEATHER/AURA" --staging "$WEATHER/AURA_resume" \
  --start 2014-06-01 --end 2014-06-30
python -m open_solar.radar_download_cache --archive "$WEATHER/AURA" --staging "$WEATHER/AURA_resume" --install-only
python -m open_solar.radar_subset --folder "$WEATHER/AURA"
~~~

## GEFCom 下一轮集合天气输入

原始雷达实验之后，已进一步核对 ECMWF 集合天气公开目录的 823 天，覆盖控制预报、扰动预报、总云量与净太阳辐射。首份原始天气的下载需要 ECDS 账号。下一轮公开数据回放将采用官方 48 小时开放延迟。[已核实的日期与时效](results/GEFCom欧洲集合天气目录.json) · [最小下载样例与下一轮方法](protocols/gefcom_tigge_access.md)


## Stanford 日内云况相似日与前夜卫星云场

先用 371 个训练期历史日建立相似日库，按当地日间七个窗口匹配屋顶、海岸与邻站的已发布天气轨迹。验证选择七地辐射与相似日模型分别占 75% 和 25%。按 PPT 的 30.0 kW，9 月为 94.15%，10 月为 96.00%，较原方案低 0.20 和高 0.17 个百分点。按论文 30.1 kW，月均为 95.0895%，原方案为 95.1059%。[方法登记](protocols/skippd_day_analogues.md) · [配对区间](results/Stanford相似日配对区间.csv)

NOAA 业务云掩膜在 2018–2019 年的 730 天中有 729 天具备全部三个起报前时距，2019 年全年有数据。独立重取三份原报文，在六个区域共核对 21,948 个像元，比例完全一致。所有 4,164 个有原始电表的评分点均有起报前卫星数据。2019 年 9 月 18 日对应的最新掩膜在起报前 45 分 31.7 秒生成。屋顶附近无云像元，西侧近海和北海岸的云像元分别为 51.55% 和 74.15%，比两小时前各增 13.69 和 12.50 个百分点。[来源和覆盖回执](results/Stanford前夜卫星档案核对.json) · [NOAA 云掩膜说明](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC01503)

在相同的训练日期和回归参数下，加入卫星的直接模型较仅用天气的直接模型提高了 9 月和 10 月精度。按 30.0 kW，分别从 84.53% 提至 85.85% 和从 92.14% 提至 92.99%。验证段最终选择原七地辐射与天气讨论模型，9 月为 94.35%，10 月为 95.83%。90 分钟卫星延迟回放得到相同的选定预报和分数。[方法登记](protocols/skippd_goes_day.md) · [同规格模型对照](results/Stanford前夜卫星逐月对照.csv) · [两种装机口径的成绩](results/Stanford按额定容量逐月.csv)

沿用屋顶数字网格实验的公共参数和来源，重新生成相似日和卫星实验。

~~~bash
common=("${stanford_wx[@]}" --discussions "$WEATHER/AFD" --discussion-fit "$RUN/discussion/skippd_2019/d1"
  --discussion-registration docs/protocols/skippd_regional_discussion.md
  --coastal "$WEATHER/HRRR_coastal" --native-flux "$WEATHER/HRRR_coastal_flux"
  --coastal-fit "$RUN/coastal/skippd_2019/d1" --coastal-registration docs/protocols/skippd_coastal_cloud.md
  --ndfd "$WEATHER/NDFD" --registration docs/protocols/skippd_ndfd_roof.md
  --analogue-registration docs/protocols/skippd_day_analogues.md)
python -m pip install h5py pyproj
python -m open_solar.goes_cloud --output "$WEATHER/GOES16"
python -m open_solar.check_goes_cloud "$WEATHER/GOES16/stanford_goes16_daily.json" "$RUN/goes_checks"
for phase in fit test delay; do
  python -m open_solar.day_analogue "${common[@]}" --phase "$phase" --output "$RUN/analogue"
  python -m open_solar.goes_day_model "${common[@]}" --phase "$phase" --output "$RUN/goes_day" \
    --satellite-registration docs/protocols/skippd_goes_day.md --satellites "$WEATHER/GOES16/stanford_goes16_daily.json"
done
~~~

## GEFCom 公开站点坐标与 NOAA 多周期短波

以论文的电站位置重算太阳位置、晴空功率、插值后的日本气象厅预报和红外云图。向验证段候选加入 NOAA CFSv2 的地面向下短波及晴空向下短波，使用同一起报周期内的原生时效。覆盖 3,296 个计划周期，其中 3,271 个周期同时取得两个变量。每组模型的选模结果和文件摘要在测试前固定，逐点复核了与旧方案相同的起报、目标时段和电表实测。[站点方法](protocols/gefcom_station_position.md) · [NOAA 产品目录](https://www.ncei.noaa.gov/products/weather-climate-models/climate-forecast-system)

| 15 个不重叠原赛月，RMSE 准确率 | 六小时更新天气 | 加入电站点位 | 加入 NOAA 短波，12 小时延迟 | 同一模型，30 小时延迟 |
|---|---:|---:|---:|---:|
| 第 4 小时 | 91.9415% | 91.9785% | 92.0477% | 92.0331% |
| UTC 日前 | 91.5753% | 91.6545% | 91.6720% | 91.6839% |
| 东澳当地零点日前 | 91.2774% | 91.4065% | 91.4377% | 91.4416% |

按 12 小时延迟计算，较只加入电站点位，第 4 小时提升 0.0692 个百分点，配对 95% 区间为 0.0323 至 0.1105。UTC 和当地日前分别提升 0.0175 和 0.0312 个百分点，两个区间均跨过零。12 和 30 小时方案的三项成绩各有 0/15 个原赛月达到 95%。两个延迟来自现代公开镜像样本，2012–2014 年的历史文件没有逐次原送达时刻。所有有实测的评分点在两种延迟下均有合格的天气周期。[12 小时原赛对照](results/GEFCom多周期短波原赛对照.json) · [30 小时对照](results/GEFCom多周期短波延迟对照.json) · [镜像发布时间核查](results/GEFCom短波预报发布时间核查.json)

逐条核对 GRIB2 报文的周期、时效、有效时刻和单位。两份同一周期的完整文件通过 NOAA 公布的 MD5，前十五条报文与分段下载逐字节一致。从 20 份独立下载的原始多变量文件比对 5,200 个短波值，最大差异为 0.000031 W/m²。旧版 12 UTC 缓存中的 1,054,300 个可配对值全部一致。新天气裁剪、源清单和数值审计已在三台学校服务器逐文件校验。[多周期天气复现](protocols/gefcom_cfs_shortwave.md)

站点位置资料把竞赛三个区域连到 CSIRO 在坎培拉的 Black Mountain、Namadgi 和 Wombat Hill。CSIRO 历史目录列出对应记录 BMSOLx、NAMPVx、WOMPVx 和名义采样间隔 1 秒。公开链接现在只提供站点和采样说明，取得原始功率后可先聚合到原赛小时，逐值确认场站与时间对应关系，再做真正的 15 分钟验收。[CSIRO 电表出处与访问复核](protocols/gefcom_meter_origin.md)

## Stanford 日前降水、锋面风险与 GEFS 集合预报

以学习出的概率估计白天功率低于晴空振幅 50% 和 72% 的风险。分别使用 HRRR 00 UTC 的小时降水、组合反射率、中高云量和露点，以及 GEFS 的六小时降水、总云和短波辐射。GEFS 先核对原始对象的上传时刻，8,288 条中 8,240 条进入回放，48 条集中在 2018 年 8 月 1–3 日且迟于起报。已有天气讨论、GOES 前夜云图、不同气象组合和风险强度均用训练段拟合和验证段选定。[HRRR 原档](https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/zarr_variables.html) · [NOAA GEFS 原档](https://registry.opendata.aws/noaa-gefs/) · [风险实验登记](protocols/skippd_front_risk.md)

| 按 PPT 30 kW，日前 RMSE 准确率 | 9 月 | 10 月 | 两月等权 |
|---|---:|---:|---:|
| 七地辐射和天气讨论 | 94.3499% | 95.8293% | 95.0896% |
| 天气讨论和卫星风险 | 94.1985% | 95.8791% | 95.0388% |
| HRRR 锋面字段 | 94.2063% | 95.8880% | 95.0472% |
| GEFS 风险概率修正 | 94.5454% | 95.7051% | 95.1252% |
| GEFS 风险强度校准 | **94.6273%** | **95.6570%** | **95.1422%** |
| HRRR 与 GEFS 风险强度校准 | 94.4852% | 95.7874% | 95.1363% |

GEFS 风险强度模型在验证段最低月准确率为 95.5494%，达到两种天气来源和幅度组合中的最高值。9 月 18 日 11–15 时的平均预测从 16.34 降到 14.12 kW，实测为 7.84 kW。当日平方误差减少 726.78 kW²，9 月净减少 449.08 kW²。两个月配对差 0.0526 个百分点，连续三日分块的 95% 区间为 −0.4301 至 +0.4469。9 月和 10 月实测样本是 17 和 27 天。增加 60 分钟 GEFS 传输缓冲后结果相同。[两种装机容量复评分](results/Stanford按额定容量逐月.csv) · [配对区间](results/Stanford集合预报风险校准配对区间.csv) · [逐日误差](results/Stanford集合预报风险校准逐日误差.csv)

历史误差动态组合的验证结果选择屋顶人工云量单模型。冻结后的 9 月、10 月分别为 93.88% 和 95.63%。另对齐 15 组既有预测，发现如果事后才能按天选最小误差的模型，9 月可到 95.30%。这项诊断量化模型互补程度，实际起报只能使用此前结束的电表和已发布天气。[组合复现登记](protocols/skippd_online_combination.md) · [动态组合逐月对照](results/Stanford动态组合逐月对照.csv) · [模型互补性](results/Stanford模型互补性诊断.csv)

## GEFCom 第二个卫星波段与模型互补性

站点附近新增日本 MTSAT-2 的 14,774 幅近红外显示图，与原红外输入的 14,783 个时刻逐一匹配。用 4 份完整原报文的 15,292 个像元验证地理映射和定标，另独立重取 41 幅图核对原件和裁剪值。按名义扫描时刻预留 90 分钟，第 4 小时、UTC 日前、东澳当地日前分别为 **92.0552%、91.6820%、91.4411%**。按 180 分钟复算为 **92.0556%、91.6758%、91.4434%**。相较旧点位及短波模型的三个配对区间均跨过零，三项分别仍有 0/15 个月达到 95%。[方法登记](protocols/gefcom_mtsat_ir4.md) · [90 分钟对照](results/GEFCom近红外原赛对照.json) · [180 分钟对照](results/GEFCom近红外延迟对照.json)

在加入 IR4 前的既有固定预测池内，即使用实测按站、按小时从候选预测范围内选理想组合，第 4 小时、UTC 日前和当地日前的 15 月均值也只有 94.43%、94.83%、94.15%。结果把后续工作指向新的站点天气和原始电表数据。[固定模型池互补性诊断](results/GEFCom事后模型互补性诊断.md)

交叉核查了 ANU 同站半小时实验的公开附件和澳洲研究数据目录。ANU 提供论文和提交元数据，目录对三个记录号返回零条。三站高频实测仍需从 CSIRO 档案方取得。[电表出处和目录检查](protocols/gefcom_meter_origin.md)

## Stanford 集合成员数量、西侧卫星和跨时次订正

扩展到 NOAA GEFS 的 21 个原始成员，共 43,512 条原档记录，43,259 条在起报前可用。252 条原文件晚到，1 个原索引缺失并确认归档对象为目录文本。原四成员的 8,288 条回执和 74,160 个有效特征逐项一致，等规格回放的两套延迟输出也和前一版逐点一致。独立核对额外成员的 96 份原件、240 个原天气字段摘要和 720 个区域数值。三个地区用原生六小时时段计算成员事件比例，按同一成员追踪上游和屋顶附近的降水变化。[集合成员复现](protocols/skippd_gefs_members.md) · [NOAA 原始集合](https://registry.opendata.aws/noaa-gefs/)

GOES-17 西侧云掩膜在临时业务标准生效后的 240 天中有 238 天在三种延迟档均覆盖全部六区。另读取 479 份原始云顶相态，按每区至少 80% 合格像元筛选，有 189 天两档六区均合格。西侧掩膜和相态各独立重取三份文件，并分别复算 21,948 个采样点。原版归档中缺少两天西侧掩膜的完整覆盖，以已判定可用的东侧原件补齐。[西侧云掩膜](protocols/skippd_goes_west.md) · [云顶相态](protocols/skippd_goes_phase.md)

前 18 UTC 和后 00 UTC 的 2,072 个六小时窗逐个核对了起止时刻。原件上传时刻符合条件的成员时效组合有 8,240 组，非零修订含 7,218 个降水、16,991 个云量、12,314 个短波值。预报提前量更长的前一期原件保持真实发布时间，配对时只使用同一预报成员和同一生效窗。独立重取 96 份原始文件核对其发布时间与报文。[前后两期的复现](protocols/skippd_gefs_revision.md)

| 日前 RMSE 准确率，PPT 30.0 kW | 9 月 | 10 月 |
|---|---:|---:|
| 原四成员及东侧云掩膜 | 94.6273% | 95.6570% |
| 全 21 成员，保持原统计量 | 94.2377% | 95.7639% |
| 全 21 成员，另加成员事件比例 | 94.4605% | 95.7838% |
| 全 21 成员，事件比例和季节加权 | 94.4996% | 95.7999% |
| 四成员改用西侧云掩膜 | 94.6513% | 95.6697% |
| 东侧云掩膜及 GOES-17 云顶相态 | 94.3722% | 95.7074% |
| 西侧云掩膜及 GOES-17 云顶相态 | 94.2606% | 95.8630% |
| 东侧云掩膜及前后两期 GEFS 修订 | 94.6021% | 95.6456% |
| 西侧云掩膜及前后两期 GEFS 修订 | **94.6733%** | **95.7015%** |

各分支在原验证期固定模型。上表沿用多轮已检视的同一测试日期，最高一组两月平均为 95.1874%。成绩基于 9 月 17 天和 10 月 27 天的功率实测。本轮新增天气资料已在学校三台服务器校验。相比原四成员方案，月均提高 0.0452 个百分点，配对 95% 区间为 −0.1188 至 +0.2157 个百分点。[额定功率逐月复评分](results/Stanford按额定容量逐月.csv) · [配对区间](results/Stanford时次订正配对区间.csv)

## GEFCom 日本气象厅月集合预报

在 824 天的京都大学原档中读取 204 期完整月集合。每期包含前日和当日 00 UTC 各初始化的一组 25 成员，提取 2.5° 网格上的日尺度降水和 700/850 hPa 相对湿度。三期独立重取的完整报文核对了 31,050 个日尺度成员值。入模使用原始三个对象记录的最晚修改时刻，同时自名义 12 UTC 发行时次预留 6 小时，另以同一组冻结权重复算 24 小时场景。15 个原赛月的全部实测评分点在两种场景中都有合规发行版。6 小时方案下，32,832 个 UTC 日前实测点中 9,432 个有起报同日的 UTC 发行版，31,752 个东澳当地日前实测点均使用较早发行版。[方法和复现](protocols/gefcom_jma_eps1.md) · [原报文目录样例](https://database.rish.kyoto-u.ac.jp/arch/jmadata/data/gpv/original/2013/04/01/) · [覆盖和时间回执](results/GEFCom日本月集合时钟.json)

| 15 个原赛月，RMSE 准确率 | 第 4 小时 | UTC 日前 | 东澳当地日前 |
|---|---:|---:|---:|
| 冻结的 NOAA 短波对照 | 92.0477% | 91.6720% | 91.4377% |
| 月集合，6 小时 | 92.0549% | 91.6635% | 91.4381% |
| 月集合，24 小时 | 92.0553% | 91.6654% | 91.4381% |

每个任务先在验证段固定模型，再逐点评分。加月集合与同规格回归器相比，三个时域的准确率变化为 +0.0008、−0.0020、−0.0091 个百分点，配对 95% 区间均跨过零。第 4 小时及两种日前各有 0/15 个月达到 95%。[主对照和配对区间](results/GEFCom日本月集合原赛对照.json) · [24 小时延迟对照](results/GEFCom日本月集合延迟对照.json) · [逐站逐月](results/GEFCom日本月集合逐站逐月.csv)

## GEFCom 日本气象厅周集合预报

从同一原始业务档案取得 949 个周集合周期，含 824 个每日 12 UTC 周期和升级后新增的 125 个 00 UTC 周期。针对 51 和 27 成员两代档案，固定提取控制预报和五对扰动成员。独立用 ecCodes 重读两个原始文件，复核 3,366 个云量及降水值。模型用同一发布周期的 0 至 96 小时原生时效，在三个站点分别计算云量和降水概率。按镜像修改时间以及自初始化 6 小时取预报，另固定权重复算 24 小时。以 6 小时回放时，三项评分点均有合规天气，其中 32,832 个 UTC 日前实测点全部使用起报同日 UTC 的周期。[方法和复现](protocols/gefcom_jma_epsw.md) · [时间和覆盖](results/GEFCom日本周集合时钟.json)

| 15 个原赛月，RMSE 准确率 | 第 4 小时 | UTC 日前 | 东澳当地日前 |
|---|---:|---:|---:|
| 冻结的 NOAA 短波对照 | 92.0477% | 91.6720% | 91.4377% |
| 周集合，6 小时 | 92.0509% | 91.6743% | 91.4326% |
| 周集合，24 小时 | 92.0503% | 91.6775% | 91.4322% |

对比同规格无周集合的残差模型，加入周集合的第 4 小时提高 0.0147 个百分点，配对 95% 区间为 0.0042 至 0.0263。最终冻结方案与已有短波模型相比，三项的配对区间均跨过零。在 6 小时及 24 小时回放中，第 4 小时和两种日前各有 0/15 个月达到 95%。[主对照](results/GEFCom日本周集合原赛对照.json) · [24 小时延迟对照](results/GEFCom日本周集合延迟对照.json) · [逐站逐月](results/GEFCom日本周集合逐站逐月.csv)

## Stanford 云层输送与连续透过率

用截至 2019 年 9 月 12 日的电表，以同一批验证日期比较近地风、GEFS 压力层和 3 公里 HRRR 的低层风湿输送。HRRR 的 950 和 925 hPa 风湿来自 407 天的 1,221 个原始周期与时效组合。原生 Lambert 风矢量先转为地球坐标，另复核 12 个原始报文字段、324 个像元和 72 个站点变量。HRRR 低层输送在 5 月至 8 月 7 日的 11–15 时验证 RMSE 从 4.95 升至 5.24 kW，在 8 月 9 日至 9 月 12 日的 35 天从 3.31 升至 4.12 kW。两段均支持沿用现有模型。[HRRR 原始档案说明](https://mesowest.utah.edu/html/hrrr/)

连续透过率回归使用相同的已发布天气，计算加入前夜云图及 GEFS 时次信息后的透过率差。在验证中，原西侧订正的最差月为 95.0269%，校准占 25% 时为 95.0970%，由此在正式测试前固定权重。按 PPT 30.0 kW 复核测试，9 月为 **94.6264%**，10 月为 **95.6820%**，分别低于原西侧订正的 **94.6733%** 和 **95.7015%**。加 60 分钟额外传输缓冲后分数相同。首日的 4,164 个评分点按原始分钟电表重算。本轮性能表继续采用西侧云图与原时次订正方案。[方法和复现](protocols/skippd_transmission_mean.md) · [两种装机口径复评分](results/Stanford按额定容量逐月.csv) · [配对区间](results/Stanford连续透过率配对区间.csv)

## GEFCom 可见光云场

从 CEReS 的 MTSAT-2 档案取得可见光快视图。以 2012、2013、2014 年的三份原生 0.01° 全圆盘和原始反照率标定复核学校服务器的裁剪结果。三幅图共核对 31,153 个裁剪值，亮度对原生反照率的 Spearman 相关为 0.9877 至 0.9977。三次扫描名义时刻为 00:32 UTC，原始扫描约在 00:57:50 UTC 结束。主回放预留 90 分钟，另固定权重重放 180 分钟。模型采用快视图亮度作为云况输入。[原始档案](https://www.cr.chiba-u.jp/japanese/database-himawari.html) · [复现方法](protocols/gefcom_mtsat_visible.md)

澳大利亚气象局的 ACCESS-R 业务预报自 2013 年 4 月 17 日起使用 0.11° 区域网格，公开公报记录了逐小时短波字段和实际业务发送时刻。现有公开目录请求未取得 2013–2014 年的原始预报样本。原始 15 分钟电表的公开历史目录复查也只取得三站采样说明。[ACCESS-R 业务公报，第 10 和 24 页](https://reg.bom.gov.au/australia/charts/bulletins/apob98.pdf) · [三站电表出处](protocols/gefcom_meter_origin.md)

计划的 3,949 幅白天影像取得 3,948 幅，三个学校服务器的天气文件摘要一致。90 分钟回放中，第 4 小时有 6,255/15,778 个白天实测点可配到合格近期影像，180 分钟为 4,719/15,778。两个日前时钟的白天评分点均有起报时可用的前一段白天影像。

| 15 个原赛月，RMSE 准确率 | 第 4 小时 | UTC 日前 | 东澳当地日前 |
|---|---:|---:|---:|
| 冻结的 NOAA 短波对照 | 92.0477% | 91.6720% | 91.4377% |
| 可见光云场，90 分钟 | 92.0550% | 91.6669% | 91.4503% |
| 可见光云场，180 分钟 | 92.0556% | 91.6656% | 91.4503% |

东澳当地日前较先前的近红外方案增加约 0.009 个百分点。同规格回归器加入可见光后，当地日前提高 0.0141 个百分点，配对 95% 区间为 +0.0011 至 +0.0277。最终冻结方案较 NOAA 短波对照的三个配对区间均跨过零。第 4 小时和两种日前各有 0/15 个月达到 95%。[主对照](results/GEFCom可见光原赛对照.json) · [180 分钟对照](results/GEFCom可见光延迟对照.json) · [逐站逐月](results/GEFCom可见光逐站逐月.csv)

## GEFCom 新增可见光时次和短波窗口

按第一项原赛任务的训练数据选定 UTC 19、20、22 时，新增 **1,336** 幅可见光影像。全部 **3,948** 幅旧影像的像元、字节数和摘要逐项一致。六份原报文覆盖两种卫星子星点，独立复核了快视图地理位置及扫描结束时间。主回放第 4 小时新增 **1,023** 个白天可评分点，覆盖率从 **39.64%** 升到 **46.13%**。第 4 小时、UTC 日前、东澳当地日前为 **92.0485%、91.6683%、91.4503%**。与原可见光方案相比三项变化分别为 −0.0065、+0.0014 和 0.0000 个百分点。三项均为 0/15 个达标月。[扩展方法](protocols/gefcom_mtsat_visible_extended.md) · [原赛对照](results/GEFCom扩展可见光原赛对照.json) · [180 分钟对照](results/GEFCom扩展可见光延迟对照.json)

NOAA 多变量业务文件及单变量时间序列均把短波标为瞬时量。从四个周期的 16 份原档核对短波及晴空短波，4,160 个值与现有缓存的最大差为 0.000031 W/m²。用相距约 88–97 公里的 Tumbarumba 塔的实测辐照作独立核查，按固定 UTC+10 解释站点时钟。按前六小时窗口对齐，第 4 小时所在全前瞻窗和两个日前时钟的白天辐照 RMSE 分别为 **86.63、89.48、92.08 W/m²**。按原瞬时标签在相邻点之间积分，分别为 218.47、218.17、219.55 W/m²。这个差异支持在光伏模型中另行检验过去六小时窗口。地面辐照只参与此项核查。[NOAA 业务档案](https://www.ncei.noaa.gov/products/weather-climate-models/climate-forecast-system) · [OzFlux 地面站](https://data.ozflux.org.au/) · [辐照对照](results/GEFCom地面辐照短波时效对照.csv)

| 15 个原赛月，RMSE 准确率 | 第 4 小时 | UTC 日前 | 东澳当地日前 |
|---|---:|---:|---:|
| 原 CFS 短波基线 | 92.0477% | 91.6720% | 91.4377% |
| 新增短波窗口，12 小时 | 92.0622% | 91.6671% | 91.4636% |
| 新增短波窗口，30 小时 | 92.0555% | 91.6716% | 91.4578% |

12 小时回放的东澳当地日前较原 CFS 提高 **0.0259** 个百分点，配对 95% 区间为 +0.0015 至 +0.0501。30 小时只延后新增窗口特征，既有 12 小时短波基线和权重沿用主回放。三项各有 0/15 个达标月。[短波窗口方法](protocols/gefcom_cfs_interval.md) · [12 小时对照](results/GEFCom短波窗口原赛对照.json) · [30 小时对照](results/GEFCom短波窗口延迟对照.json)

## Stanford 起报前的原始网格降水

归档 **518 天**、两种网格、七个地点的原始 12 小时降水概率与 6 小时降水量。45 分钟及 105 分钟缓冲各从原报文单独筛选，完整核对 **17,994** 个预报时段和 **210** 个原始格点值。8 月 9 日到 9 月 12 日的 35 天验证期内，与白天评分重合的 6 小时降水量在全部七个地点均为零。最差验证月，原西侧订正为 **95.0269%**，加入降水的最佳组合为 **95.0073%**。再用 1–8 月开发期的四个前推验证块检验雨天效果。按起报前屋顶降水预报判定的 2,135 个湿时段内，RMSE 为 **4.9116→4.9135 kW**。正式评分仍沿用西侧云图和 GEFS 时次订正模型。[原报文与复现](protocols/skippd_issued_precip.md) · [固定验证](results/Stanford网格降水验证对照.csv) · [前推湿时段对照](results/Stanford网格降水湿时段对照.json)


## Stanford 日前低辐照幅度订正

先在测试前的四段顺推开发期检验低辐照订正。219 天的 RMSE 准确率由 91.3053% 提高到 91.8410%，38 个触发日中 31 天改善。正式拟合使用截至 2019 年 8 月 7 日的 366 个完整实测日。将 GEFS 日辐照比降至历史第 10 百分位以下作为触发条件，把单调校准的晴空功率和原模型各取 50%。35 天固定验证窗内没有触发。正式测试仍按既定起报和评分窗回放，两个有实测的月份共 4,164 个有效点。[冻结规则与代码](protocols/skippd_gefs_amplitude/README.md)

9 月的改善来自 9 月 18 日一个有实测的触发日，49 个白天点改变，当日预测电量从 112.34 降至 88.19 kWh，实测为 67.80 kWh。原始 GEFS 对象的最晚归档时间为 04:45 UTC，发出预测的时间为 06:45 UTC。增加 60 分钟接收缓冲后，所有 31,392 个输出逐点一致。低辐照方法的增益在本次有观测的正式测试中集中于这一天。[月度评分和容量复算](results/Stanford按额定容量逐月.csv) · [冻结与独立复核摘要](protocols/skippd_gefs_amplitude/results/summary.json)

另取得 NOAA NAM 12.2 公里的 2019 年原始业务天气。6 至 12 月中有 164 天全部时次和字段完整。用 38 个早期实测日拟合后，在相同的 35 天验证窗，原模型、融合 25% NAM 和融合 50% NAM 的两月等权准确率分别为 95.6270%、95.5940% 和 94.6173%。按验证结果保留原模型，NAM 比较止于 9 月 12 日。[数据来源、开发结果和复现](protocols/skippd_nam218/README.md)

## GEFCom 机场天气及 CFS 长波水汽

下载 2012 至 2014 年堪培拉机场的 6,001 条原始 TAF 报文。独立复取的 22 条报文逐字节一致。发现 128 条原报文编码时刻与归档标签不同，回放对每个版本取较晚时间。按 60 分钟和 180 分钟两种发报缓冲复算。主回放在第 4 小时、UTC 日前、东澳当地日前分别覆盖 14,149、10,746、10,625 个白天有实测评分点。[机场原件处理和复跑](protocols/gefcom_canberra_taf.md)

CFS 长波与整层水汽的 3,296 个业务周期全部取得。16 份带多变量的原 GRIB2 共核对 6,240 个值，最大差为 0.000016，差异来自存储精度。12 小时为主场景，30 小时对照只延后新增气象输入，保留原 CFS 短波基线。[原件抽取和复跑](protocols/gefcom_cfs_atmosphere.md)

| 15 个原赛月，RMSE 准确率 | 第 4 小时 | UTC 日前 | 东澳当地日前 |
|---|---:|---:|---:|
| 较早 CFS 短波窗口，12 小时 | 92.0622% | 91.6671% | 91.4636% |
| 新增长波水汽，12 小时 | 92.0589% | 91.6821% | 91.4664% |
| 新增长波水汽，30 小时 | 92.0571% | 91.6901% | 91.4520% |
| 新增机场预报，60 分钟 | **92.0841%** | **91.6902%** | **91.4778%** |
| 新增机场预报，180 分钟 | 92.0801% | 91.6895% | 91.4658% |

相同规格的第 4 小时模型加入机场天气后，60 和 180 分钟场景分别增加 0.0343 与 0.0264 个百分点，按连续三个月重采样的配对 95% 区间分别为 +0.0173 至 +0.0499 和 +0.0061 至 +0.0441。长波水汽对当地日前的同规格增量在 12 小时场景为 0.0247 个百分点，延后至 30 小时为 0.0076 个百分点，后者的区间包含零。两项实验各复核 135 个逐点预测产品，45 个无新增天气的同规格模型分别与原短波窗口模型逐字节一致。[机场原赛及延迟对照](results/GEFCom机场预报原赛对照.json) · [机场配对核查](results/GEFCom机场预报配对核查.json) · [长波水汽原赛对照](results/GEFCom长波水汽原赛对照.json) · [长波水汽配对核查](results/GEFCom长波水汽配对核查.json)

用首个任务的训练段核对机场天气的空间扩展。五个近端机场在现有文本镜像里均无可用于评分时段的历史天气。悉尼机场距堪培拉约 236 公里，按预报风向筛选的东北来流情形覆盖当期 6,929 个白天实测点中的 309 个。该核查仅确定候选天气输入的可用性。[上游机场早期覆盖](results/GEFCom上游机场早期覆盖.json)

## 悉尼来流与卫星序列诊断

悉尼机场业务资料覆盖 827 天的 5,448 条报文。将悉尼天气限于堪培拉的东北来流条件后，两个天气接收延迟共独立复核 135 份任务预测，冻结的堪培拉对照在条件外逐点一致。60 分钟场景的第 4 小时、UTC 日前、澳东当地日前分别为 **92.0851%、91.6900%、91.4784%**，与堪培拉方案分别相差 +0.00093、−0.00024、+0.00065 个百分点。正式三个时域各有 0/15 个达标月。[悉尼来流预登记和复跑](protocols/gefcom_sydney_taf/README.md) · [逐点配对核查](results/GEFCom悉尼来流配对核查.json)

第 4 小时有 1,512 个实测点满足 60 分钟来流条件。在这些点用同规格模型时，增量为 0.0887 个百分点，95% 配对区间为 +0.0151 至 +0.1667。冻结权重后最终有 483 个正式评分点发生变化。若把所有符合来流规则的评分点的误差设为零，15 个月的第 4 小时等权分数也只有 92.47%。该计算用于判断来流条件覆盖量对潜在改善的限制。[配对和覆盖核查](results/GEFCom悉尼来流配对核查.json)

为判断辐照误差，提取原赛三站周围的 4 公里、半小时 NSRDB 格点。事后目标时段的辐照在整个期内的诊断分数低于已发布方案。2013 年由 MTSAT-1R 替班的完整日期中，4,086 个第 4 小时有实测点的既有方案为 92.23%，NSRDB 诊断为 83.89%。在其余日期，同一评分点上的对应结果为 91.91% 和 91.95%。2012 年另一个替班期内，NSRDB 与 Canberra ACDB 共同日照时段的辐照 RMSE 为 263.76 W/m²，此样本的其他日期为 93.76 W/m²。两个检验使用相同日历规则，卫星定标和产品处理差异仍需用原生影像验证。[NSRDB 误差诊断](protocols/gefcom_nsrdb_diagnostic/README.md) · [官方卫星排班](https://www.data.jma.go.jp/mscweb/en/operation/mtsat.html)

澳大利亚气象局 ACCESS-C 原始小时业务天气已定位到 NCI 项目 `rr4`。2012 年为约 5 公里，2013 年 10 月至原赛结束为约 4 公里。悉尼区和维州塔州区覆盖堪培拉。公开接口目前只能查询档案说明，接入原始辐照和云量需要项目权限。电表则已定位三条对应 CSIRO WebbeR 流，公开目录仍缺同站同周期的高频读数。[原天气与电表的来源和首批验证范围](protocols/gefcom_weather_access.md)


## 逐星校准和滚动功率偏差订正

使用原始导航、扫描结束时钟与两次换星边界做卫星身份复核。逐星校准以 2012 年更早的备份期和各折截止前的可用影像为输入。90 分钟的第 4 小时、UTC 日前、澳东当地日前为 **92.0837%、91.6974%、91.4813%**，相对堪培拉参考为 −0.0004、+0.0072 和 +0.0035 个百分点。在 2013 年实际使用 MTSAT-1R 的白天评分点中，逐星方案的三项均低于同规格的共用校准。对照回放比较使用同一冻结权重，以名义时刻加 30 分钟限制最晚全盘扫描完成，再预留 90 或 180 分钟。45 个冻结模型、135 份逐点产品与三站原 IR1 序列通过独立复核。[逐星试验与复做](protocols/gefcom_mtsat_sensors/README.md) · [配对明细](results/GEFCom逐星校准配对核查.json)

滚动订正从同站历史中只读取已经结束的电表区间和当时已发出的同类预测。每折只在原验证段冻结系数，三个时域各有 6、5 和 7 个任务启用订正。相对原基线，正式三项分别增加 **0.0321、0.0169 和 0.0316** 个百分点，三个主场景配对区间均包含零。敏感性回放增加 60 分钟电表延迟，并使用 180 分钟的机场天气。该回放为 92.1092%、91.7020% 和 91.5152%。独立按原始站点、评分掩码和时间配对核验 135 个产品，复算了 4,677 个点的过往电表选择和修正。[滚动订正与复做](protocols/gefcom_online_bias/README.md) · [配对明细](results/GEFCom电表滚动订正配对核查.json)

CSIRO 2014 年的原始 WebbeR 首页明确列出公开小时均值，以及更高频资料的联系渠道。2018 年系统说明记录历史访问须由管理员批准。三站公开监测链接的实物为图像，且可回放样本的年月晚于竞赛。[原始开放范围与仪表出处](protocols/gefcom_meter_origin.md)

## GEFCom 时间顺序融合与三站区域残差

| 模型 | 第 4 小时 | UTC 日前 | 悉尼当地日前 |
|---|---:|---:|---:|
| 滚动电表订正 | **92.1162%** | **91.7071%** | **91.5094%** |
| 时间顺序融合 | 92.0992% | **91.7071%** | 91.4513% |
| 三站区域残差 | 92.0828% | 91.7049% | 91.4704% |

两个方案分别冻结 45 组模型，独立核验 90 和 135 份逐点预测，评分沿用原始电表及缺测掩码。区域残差相对同规格的堪培拉对照，在 UTC 日前提高 0.0147 个百分点，较当前最优仍低 0.0022 个百分点。表中三个方案的三个时域各有 0/15 个达标月。[时间顺序融合](protocols/gefcom_issue_blend/README.md) · [区域残差复现](protocols/gefcom_regional_residual/README.md) · [区域残差独立复核](results/GEFCom区域残差配对核查.json)

以目标时段实测诊断共同误差，按晴空曲线折算的共同项解释第 4 小时、UTC 日前、悉尼当地日前平方误差的 67.36%、68.81% 和 70.38%。即使允许实测在九支现有预测的逐点范围内取最接近值，三项也只有 92.41%、92.03% 和 91.89%。2013 年 8 月在扣除按实测反算的区域共同误差后仍只有 92.93%、92.88% 和 92.72%。这些计算把区域天气输入与站点剩余误差列为两个待检验方向，正式评分采用上表。[区域误差逐站逐月](results/GEFCom区域误差归因逐站逐月.csv)

学校服务器已复现 2013 年 MTSAT-1R 原始云运动样本。堪培拉 350 公里内有 17 条矢量，其中 11 条质量标记满足筛选。追加核对四个原赛前 00 UTC 周期，每周期同半径内有 23 至 177 条合格矢量，红外在其中一个周期有覆盖。15 分钟电表验真流程也已在学校服务器执行，使用合成高频输入覆盖夏令时、缺测和单位，使用原赛 59,112 条小时实测核对容量与原始标签。正式 15 分钟成绩仍需接入同期三个站的高频功率。[云运动原件](protocols/gefcom_gdas_amv/README.md) · [电表验真及接入](protocols/gefcom_raw_meter/README.md)

## GEFCom 卫星云区形态、大幅误差和原始云运动

| 冻结模型 | UTC 第 4 小时 | UTC 日前 | 悉尼当地日前 |
|---|---:|---:|---:|
| 滚动电表订正 | **92.1162%** | **91.7071%** | **91.5094%** |
| 卫星云区形态与位移 | 92.1119% | 91.6582% | 91.4232% |
| 云况大幅误差混合 | 92.1053% | 91.6894% | 91.4961% |

两个新模型各冻结 45 组，分别核查 90 和 135 份完整预测，三个时域各有 0/15 个达标月。大幅误差混合模型在白天给出的平均事件概率为 0.34%–0.63%，实测频率为 4.91%–6.37%。训练期拟合的基准残差过小可能解释这项差距。下一轮用时间顺序的样本外预测重建历史误差标签，检验概率校准和功率评分是否同时改善。[影像范围和位移回放](protocols/gefcom_cloud_context/README.md) · [大幅误差训练与独立复做](protocols/gefcom_cloud_error/README.md) · [逐站逐月评分](results/GEFCom云况大幅误差逐站逐月.csv)

下载并验真 16 个赛前日期各两个原始云运动周期。按业务周期后 7 小时数据可用的假设，同日 12 UTC 原始矢量在白天第 4 小时的 70 组配对影像上，温差 RMSE 为 7.48 K，较影像自行求位移的 8.44 K 低 0.96 K。95% 按日配对区间为 −2.17 至 +0.37 K。接收改用 12 小时后，这些起报沿用 00 UTC 周期。此次为赛前原始影像对照，待正式电表回测验证功率增益。[原报文与白天配对](protocols/gefcom_amv_weekly/README.md)

Stanford 原始 2019 年发布和更新的 SolarBench 镜像均已复验。镜像包含的两个功率标签集合与 Stanford 发布索引在固定 PST 时间基准下逐条一致，11–12 月仍缺同屋顶功率。ARENA 和 NREL 的独立公开项目报告及附件也已核对，GEFCom 三站原始高频电表仍待同期导出。[两套原电表公开来源核查](protocols/gefcom_stanford_meter_release/README.md)

## GEFCom 用样本外误差校准大幅偏差

| 正式时域 | 滚动电表订正 | 样本外误差校准 | 差值（百分点） | 95% 配对区间 |
|---|---:|---:|---:|---:|
| UTC 第 4 小时 | **92.1162%** | 92.1103% | −0.0058 | −0.0290 至 +0.0126 |
| UTC 日前 | 91.7071% | **91.7127%** | +0.0056 | −0.0121 至 +0.0260 |
| 悉尼当地日前 | 91.5094% | **91.5772%** | +0.0677 | +0.0137 至 +0.1178 |

用先前已经签发的历史预测和随后结束的电表区间构造样本外误差。每折先估计大幅高估、普通偏差和大幅低估的概率，再用一个后续区段校准概率，第三个区段冻结采用的模型。45 组拟合、90 份预测均独立核对时间分界和原始电表，官方三项各有 0/15 个达标月。延迟回放为 **92.1012%、91.7075%、91.5646%**，同比滚动订正分别相差 −0.0081、+0.0055、+0.0494 个百分点。[预登记和复现](protocols/gefcom_prequential_tail/README.md) · [逐站成绩](results/GEFCom样本外大幅误差逐站逐月.csv) · [正式配对核查](results/GEFCom样本外大幅误差配对核查.json)

悉尼当地日前白天实测的大幅偏差概率为 6.16%，校准前后平均预测为 4.76% 和 6.11%。多分类 Brier 分数由 0.12201 降至 0.11976。功率准确率仍按原始全日窗口评分。[逐点及概率核查](results/GEFCom样本外大幅误差配对核查.json)

## Stanford 按日配对复核

按原始分钟电表完整区间独立校验。30.0 kW 口径下，9 月第 4 小时为 95.0061%，高出验收门槛 0.0061 个百分点。低辐照订正把 9 月日前从 94.6733% 提高到 95.1414%，增量来自 9 月 18 日的 49 个白天点。按同一月的三日区块做配对重采样，9 月日前增量的 95% 区间为 0 至 +1.2194 个百分点。月准确率仍按原评分窗验收，按日及白天单列结果用于评估余量。[原始电表独立复算和按日配对](protocols/skippd_stress_audit/README.md)

## GEFCom 卫星风的正式电表检验

在学校服务器验真 29 个开发日期和 45 个原赛日期的 12 UTC 原始报文，共 74 个周期。只在赛前电表上配置的订正幅度为零。原赛第 4 小时覆盖 1,097 个有实测且同时满足影像和风矢量时钟的评分点，占 32,697 个实测评分点的 3.36%。固定幅度对照为 92.0333%，原方案为 92.1162%。依据正式电表将所有受支持点的误差置零作事后上限检验，结果为 92.5168%。[原件、冻结和同点评分](protocols/gefcom_amv_power/README.md)

Stanford 第 4 小时追加了两种电表延迟的探索性回放，四个候选月分均达到 95%。15 分钟延迟的 9 月、10 月为 95.0103%、95.9898%，60 分钟延迟为 95.0019%、95.9833%。两种延迟的平均成绩均低于官方基线，正式仍采用 95.0061%、96.0648%。[同点与延迟复算](protocols/skippd_stress_audit/exploratory_4h/README.md)

## GEFCom 云况变化正则订正与固定半力度回放

| 预报方案 | UTC 第 4 小时 | UTC 日前 | 悉尼当地日前 |
|---|---:|---:|---:|
| 按赛前历史月验证选型 | 92.1116% | 91.7480% | 91.5586% |
| 预登记固定半力度，主回放 | **92.1829%** | **91.8258%** | **91.6391%** |
| 预登记固定半力度，延迟回放 | 92.1731% | 91.8181% | 91.6619% |

各折在历史中按时间向前拟合，再在后续完整月份检验。预登记的半力度组对所有原赛月沿用同一权重，各折仍只使用冻结前资料训练。该组另导出了完整四步或 72 步预报，有 454,518 个非评分步逐点沿用基线。90 份固定组预测和 90 份历史选型预测均独立复算原电表。固定组主场景分别比之前三条时域最强的冻结结果提高 0.0667、0.0778 和 0.0620 个百分点，三项的连续三月配对区间均高于零。按南半球四季拆分，三个时域每季的月份等权差值均为正。各时域仍有 0/15 个达标月。[方法、两种规则和复现](protocols/gefcom_transition_scale/README.md) · [正式固定组配对](results/GEFCom预登记半力度配对核查.json) · [逐月结果](results/GEFCom预登记半力度逐站逐月.csv) · [分季节诊断](results/GEFCom预登记半力度分季节.csv)

堪培拉 GFS 原始预报试验核对了 148 个周期的历史收件时间，其中 142 个通过字段检查。有限覆盖下，UTC 日前从 91.7071% 提高到 91.7132%，覆盖 1,230 个评分点。邻站历史电表的持续出力订正在第 4 小时只提高 0.0034 个百分点，配对区间包含零。另在 ECMWF 业务档案中核实 12 UTC 起报的 12–36 小时向下短波积分，原始有效区间正好与 UTC 日前评分日重合。逐周期历史送达时刻尚待验证。[原始 GFS 云量回放](protocols/gefcom_gfs_cloud/README.md) · [ECMWF 三个季节样本](protocols/gefcom_gfs_cloud/acquisition/ecmwf_daily_extension.md) · [邻站状态复核](protocols/gefcom_peer_envelope/README.md)

## Stanford 以屋顶几何修正第 4 小时的区间内形状

在早期验证段固定规则，用屋顶太阳几何重分配同一次起报的第 13–16 步。正式 10,497 次起报的四点均值最大变化为 3.55×10⁻¹⁵ kW。按 30.0 kW，9 月和 10 月分别提高 0.0545 和 0.0695 个百分点，逐月配对 95% 区间分别为 +0.0134 至 +0.1101、+0.0448 至 +0.1130 个百分点。官方评分器逐点核对原电表，实测数为 16,778。[预登记、两种容量及原始掩码复核](protocols/skippd_lead_shape/README.md)
