# GEFCom 接入堪培拉原始 GFS 三层云量

从 Iowa State MTArchive 取得 949260 点的历史 GFS 原始报文。网格点为南纬 35.40°、东经 148.98°，报文含原始起报、61 个间隔三小时的预报时刻及地面低、中、高云量。温度、露点与累计降水也按原栏位读取。三层云量经过固定透过率代理转换，直接短波辐照量需另寻来源。[IEM 档案说明](https://mesonet.agron.iastate.edu/archive/schema.php) · [2013 年 8 月 15 日固定原件](https://mtarchive.geol.iastate.edu/2013/08/15/bufkit/00/gfs/gfs3_949260.buf) · [天气获取与验真](acquisition/README.md)

固定 29 个赛前和 45 个原赛日期，各两个起报周期。148 份原始文件的历史收件时间和 SHA-256 均核对，142 个周期通过字段可用检查。其余六份各有一个 101% 的原云量值，保留原件和异常回执。回放用原文件的历史 Last-Modified 与模式起报后 6 或 12 小时二者中较晚者作为可用时钟，且原预测时只用同一个已可用周期的两个相邻时效插值。无法使用时逐点沿用同一滚动订正预测。[电表回放预登记](registration.md)

| 正式时域 | 原电表评分点 | 三层云量支持点 | 滚动订正 | 冻结 GFS 订正 |
|---|---:|---:|---:|---:|
| UTC 第 4 小时 | 32,697 | 1,216 | 92.1162% | 92.1166% |
| UTC 日前 | 32,832 | 1,230 | 91.7071% | 91.7132% |
| 悉尼当地日前 | 31,752 | 1,747 | 91.5094% | 91.4995% |

三个时域各有 0/15 个达标月。90 份完整产品用第二套解码后的层云表重算选用的时钟、天气插值、功率改动和原始电表评分。UTC 日前的同点支持子集提高 0.0295 个百分点。较小的先导覆盖量保留在表中。[逐阶段配对检查](../../results/GEFCom原始GFS云量配对核查.json) · [逐月全窗与支持子集](../../results/GEFCom原始GFS云量逐月.csv)

## 复现

`$RELEASE` 的 `inputs/weather/GFS_CANBERRA_BUFKIT` 保存原报文及两个隔离的来源清单。读取 `$RELEASE/references/gfs_cloud/prior_manifest.sha256` 作为 `$SNAPSHOT`。先使用开发天气冻结三个时域，再使用独立的原赛天气重算。

~~~bash
weather="$RELEASE/inputs/weather/GFS_CANBERRA_BUFKIT"
reg=docs/protocols/gefcom_gfs_cloud/registration.md
common=(--release "$RELEASE" --snapshot "$SNAPSHOT" --weather "$weather" --data "$DATA" --registration "$reg" --output "$RUN/gfs_cloud")
python -m open_solar.gefcom_gfs_cloud "${common[@]}" --phase fit \
  --index "$weather/development_cycle_index.csv" \
  --index-sha f5444bac39f9a26b5d4e704d320f1b45c44dd1246162628ee1eb292e2fa3d31f
python -m open_solar.gefcom_gfs_cloud "${common[@]}" --phase replay \
  --index "$weather/formal_cycle_index.csv" \
  --index-sha 0799806028f0b80ec031519b16be50da8897adabca3fe5c50e57716e2215e7e1
python -m open_solar.verify_gfs_cloud --release "$RELEASE" --result "$RUN/gfs_cloud" --weather "$weather" \
  --formal-index "$weather/formal_cycle_index.csv" --formal-surface "$weather/formal_surface.csv" \
  --formal-receipt "$weather/formal_receipt.json" --development-index "$weather/development_cycle_index.csv" \
  --development-surface "$weather/development_surface.csv" --development-receipt "$weather/development_receipt.json" \
  --registration "$reg" --source open_solar/gefcom_gfs_cloud.py --output "$RUN/gfs_cloud_audit"
~~~
