# GEFCom 同日云运动报文的时效对照

学校归档从 16 个固定赛前日期的 NCEP GDAS 原始文件中读取 MTSAT 的卫星风矢量。00 UTC 取得 8,665 条合格矢量，12 UTC 取得 5,408 条，各重算 432 行波段、气压和距离组合。新增原件采用 HTTP 字节范围读取，00 和 12 UTC 分别节省 62.2% 和 63.5% 的传输量。00 UTC 对照用四个完整原件校验原生偏移和观测数，12 UTC 的每条观测均从留存的原生报文重新解码并比对同一取值。[00 UTC 原件核验](verification.json) · [12 UTC 原件核验](verification_12utc.json) · [NOAA 原业务资料目录](https://gdex.ucar.edu/datasets/d337000/)

只用 00 UTC 观测时，在两种接收时钟共有的第 4 小时白天样本中，14 日同像元的 IR1 影像温差 RMSE 为 10.67 K，同幅影像自己估计位移为 9.58 K。该分组按影像初步核查完成后补算，位移按目标名义时刻外推，验证扫描时刻仅用于核对实况。[固定核查方案](registration_00utc.md) · [全部影像核查](transport_00_summary.json) · [白天与相同起报子集](transport_00_daylight.json)

随后冻结同日新旧周期对照，使用起报为 19–23 UTC 的白天目标。12 UTC 周期按 7 小时接收假设于 19 UTC 可用。若假设需 12 小时，则这批起报沿用 00 UTC 周期。四支方法使用同一组目标像元。列表数值为按日期等权的 IR1 影像温差 RMSE，单位为影像显示 K。[同日配对预登记](registration_recency.md) · [逐起报表](recency_daylight_pairs.csv) · [配对区间](recency_summary.json)

| 时距 | 配对日期 | 配对影像 | 静止 | 影像自身位移 | 00 UTC 报文 | 12 UTC 报文 |
|---|---:|---:|---:|---:|---:|---:|
| 1 小时 | 14 | 60 | 7.14 | **6.37** | 7.46 | 7.09 |
| 3 小时 | 14 | 70 | 8.71 | 7.59 | 9.53 | **7.07** |
| 4 小时 | 14 | 70 | 9.90 | 8.44 | 10.34 | **7.48** |

新周期在第 4 小时的比较中相对影像自身位移低 0.96 K，按日配对的 95% 区间为 −2.17 至 +0.37 K。两种接收假设产生不同的可用周期，后续在电表回测中应单独衡量可用性延迟与实际功率改善。[按日配对区间](recency_summary.json)

## 从原件复查

从证据目录的 `inputs/weather/GDAS_MTSAT_AMV/weekly_00` 和 `weekly_12` 复制两组 `cycles` 到独立工作目录。两组各含原件取段、原偏移和核验记录，特征压缩表保持原始 SHA-256。在 Python 3.12 中用 `earth2bufr==0.1.1 pyarrow==26.0.1` 解码。复跑 00 UTC 原件逐字节比对时，在两个工作目录的同级保留 `amv-pretest-march2013` 中的四份完整对照档案。按需重取原件时，分别从工作目录执行 `acquire_amv.py`，下载也生成每个报文的字节范围回执。[完整原件对照方法](../gefcom_gdas_amv/README.md) · [00 UTC 特征来源](features_receipt.json) · [12 UTC 特征来源](features_receipt_12utc.json)

~~~bash
protocol="$PWD/docs/protocols/gefcom_amv_weekly"
weather="$RELEASE/inputs/weather/GDAS_MTSAT_AMV"
mkdir -p "$RUN/amv_00" "$RUN/amv_12" "$RUN/amv-pretest-march2013"
cp "$weather"/march_pretest/prepbufr.gdas.201303*00.nr "$RUN/amv-pretest-march2013/"
cp "$RELEASE"/references/gefcom_independent_operational/march_pretest/*.json "$RUN/amv-pretest-march2013/"
for hour in 00 12; do
  cp "$protocol"/{acquire_amv,aggregate_amv,audit_amv,extract_mtsat_amv}.py "$RUN/amv_$hour/"
  cp -R "$weather/weekly_$hour/cycles" "$RUN/amv_$hour/"
done
(cd "$RUN/amv_12" && git apply --unidiff-zero "$protocol/12utc.patch")
for hour in 00 12; do
  (cd "$RUN/amv_$hour" && python3.12 aggregate_amv.py && python3.12 audit_amv.py)
done

image="$RELEASE/inputs/weather/MTSAT/australia_motion.npz"
python -m open_solar.amv_transport_check --winds "$weather/weekly_00/amv_winds.csv.gz" \
  --image "$image" --registration "$protocol/registration_00utc.md" --output "$RUN/amv_00_transport"
python -m open_solar.amv_daylight_diagnostic --pairs "$RUN/amv_00_transport/issue_pairs.csv" \
  --output "$RUN/amv_00_transport/daylight_diagnostic.json"
python -m open_solar.amv_recency_check --winds-00 "$weather/weekly_00/amv_winds.csv.gz" \
  --winds-12 "$weather/weekly_12/amv_winds.csv.gz" \
  --sha12 25fe429e5403f0e21ed23aa933e079914fdc71edc8d0801aeafcb58c39630186 \
  --image "$image" --registration "$protocol/registration_recency.md" --output "$RUN/amv_recency"
~~~
