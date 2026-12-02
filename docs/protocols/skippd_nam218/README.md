# Stanford 光伏回测的原始 NAM 区域预报

本实验用 NOAA NCEI 保存的 NCEP NAM Grid 218〔12.191 公里〕业务预报回放 Stanford 屋顶光伏预测。公开 NAM 3 公里 CONUS Nest 入口的 2018–2019 样本未检索到原始文件。Grid 218 的公开历史对象最早在本次目标窗口中返回完整数据的日期为 2019-06-18。一次完整的档案提取保留 2019-06-01 至 12-31 的 214 个日历日期，其中 164 天的六个时次和六个字段完整。开发期版本保留至 9 月 12 日，104 天中有 68 天完整。[NCEP NAM 模型与分辨率](https://emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/nam.php) · [NCEI NAM 产品说明](https://www.ncei.noaa.gov/products/weather-climate-models/north-american-mesoscale) · [NCEI 历史 Grid 218 目录](https://www.ncei.noaa.gov/thredds/catalog/model-nam218-old/catalog.html)

逐日使用 00 UTC 起报的 F15、F18、F21、F24、F27、F30。字段包含地表向下短波辐照、全层云量、925/950 hPa 与 2 米相对湿度，以及同一预报中截至每个时次的原始 3 小时累计液态降水。短波、云量和湿度是瞬时值。固定取 7 个地点最近的原始格点，屋顶最近点为 37.44954°N、122.21681°W，距屋顶约 4.53 公里。每条记录保留原始对象 URL、归档发布的完整对象 MD5、字节清单摘要、报文范围、报文 SHA-256，以及 GRIB2 起报和有效区间。两个独立整文件样本与索引范围读取得到的 12 条报文摘要和 84 个格点值一致。[NCEI 原始对象目录](https://www.ncei.noaa.gov/oa/prod-model/index.html#north-american-mesoscale-model/access/historical/forecast/) · [NCEP 原始产品字段说明](https://www.nco.ncep.noaa.gov/pmb/products/nam/)

日前决策时刻为前一日 23:45 太平洋当地时间。业务资料记录 00 UTC NAM 产品通常在约 01:37 UTC 可用，本回放按起报后 6 小时估计最早可用时刻。NPZ 保留 `estimated_available_utc`，归档 HTTP 时间仅用于识别档案对象。历史实际接收时刻没有逐对象记录。[NOAA/NOS 业务资料表 2.2](https://cdn.ioos.noaa.gov/attachments/2019/03/Coastal-Ocean-Modeling-Framework-on-NOAAS-High-Performance-Computer.pdf#page=23)

## 仅开发期的逐日比较

先用该原始格点在各有效时刻的晴空水平辐照归一化瞬时短波。只在晴空水平辐照 ≥35 W/m² 的相邻入选时次之间线性插值，转为屋顶几何下的光伏包络，再用一个无截距增益校准。38 个可用历史日期和 1,368 个实测完整 15 分钟点参与拟合，最后实测区间结束于 2019-08-08 00:00 PDT 或更早。校准增益为 1.05164956。档案完整且插值有支撑的点使用指定混合权重，其余点沿用冻结的西侧云图与 GEFS 时次订正基线。

| NAM 权重 | 8 月 RMSE 准确率 | 9 月 RMSE 准确率 | 两月等权 RMSE 准确率 |
|---|---:|---:|---:|
| 0% | 96.2270% | 95.0269% | 95.6270% |
| 25% | 96.1354% | 95.0526% | 95.5940% |
| 50% | 95.5018% | 93.7327% | 94.6173% |

验证使用 8 月 9 日至 9 月 12 日的全部 35 天、3,360 个实测点。29 天有完整原始 NAM 输入，共有 1,044 个点有资格使用 NAM。25% 权重的等权准确率变化为 -0.0330 个百分点，配对三日块自助法 95% 区间为 -0.7122 至 +0.3513 个百分点。固定比较保留 0% 权重，9 月 13 日及以后未作该方法的预测评分。

## 复现

提取依赖 Python、NumPy、Requests 和 ecCodes，并使用可访问 NCEI 的 HTTPS 连接。两次提取复用逐日缓存。数据清单中 `native_bounds_h` 分别给出原始时段的起止小时，`values` 的轴为日期、原始预报小时、地点和变量。

```bash
python nam218_extract.py --folder nam-cache --output nam-pretest --start 2019-06-01 --end 2019-09-12 --jobs 8
python nam218_extract.py --folder nam-cache --output nam-through-2019 --start 2019-06-01 --end 2019-12-31 --jobs 8
python verify_nam218_pilot.py --pilot native_nam_pilot.json --compact nam-pretest
```

验证脚本使用项目的 `open_solar.data` 和 `open_solar.run`，以及冻结的 `revision_west` 35 天验证点逐点回放、原始 2019 光伏电表、原模型冻结参数。脚本核对冻结回放的 SHA-256、原验证准确率和屋顶几何，拟合只读截止时刻之前的电表观测。

```bash
python validate_nam_roof.py \
  --nam nam-pretest --baseline revision-west-pretest.csv.gz \
  --frozen revision-west/frozen.json --meter 2019_pv_raw.csv --output nam-validation
```

| 交付物 | SHA-256 |
|---|---|
| 开发期 `stanford_nam218.npz` | `46da44bbec8703bb4f9710908b52808c9ec2fc860633e181998f1f5554a63d1c` |
| 截至 12 月 `stanford_nam218.npz` | `707780af2d22b6a8205f1e4dcad7300aa739a9a6f20b8ac1e282a94c478ad131` |
| 冻结基线验证回放 | `5d5c9e680e710044b42f13a94e7420070506e2192bf0addd4363dbdaed01bf9d` |
| 三种权重逐点评分回放 | `fb6ad0a5bf87a6bc3d40369dacb9b068cde84e7017980e731b570fd14cea1385` |
