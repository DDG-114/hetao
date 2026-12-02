# GEFCom 多周期 NOAA 短波辐射

在每个目标时刻，用原始业务预报的向下短波与晴空向下短波比值以及临近格点变化修正点位模型。对四个起报周期和第 6 至 90 小时的原生六小时间隔报文核对有效时刻，插值只在同一模式周期的两个端点间进行。主实验预留 12 小时，另将发布延迟改为 30 小时用同一验证选择重放。原赛年份没有逐文件原发布时刻，延迟来自近期公开镜像的文件时间。以相同原始电表和目标窗复算。[NOAA 档案](https://www.ncei.noaa.gov/products/weather-climate-models/climate-forecast-system) · [发布镜像样本](../results/GEFCom短波预报发布时间核查.json)

先按综合回测说明准备 `cycle_inputs`、六小时业务天气和冻结预测。以下均为新回放，从训练段重建各自签名和模型。

~~~bash
geo_common=("${cycle_inputs[@]}" --two-fit "$RUN/civil_weather"
  --two-weather "$WEATHER/JMA_cycles/australia_jma_cycles.npz"
  --two-source "$WEATHER/JMA_cycles/source.json"
  --two-registration docs/protocols/gefcom_civil_weather.md
  --four-weather "$WEATHER/JMA_operational/australia_six_hourly.npz"
  --four-source "$WEATHER/JMA_operational/source.json"
  --ops-registration docs/protocols/gefcom_sixhour_cycle.md --original "$RUN/operational")

python -m open_solar.cfs_flux_cycles --output "$WEATHER/CFS_four"
python -m open_solar.cfs_flux_cycles --full-check 2013-04-01T06:00:00+00:00 --output "$RUN/cfs_native_check"
python -m open_solar.cfs_flux_check --root "$WEATHER/CFS_four" --prior "$WEATHER/CFS/australia_cfs.npz" \
  --output "$RUN/cfs_compact_audit.json"
for phase in fit seal test official; do
  python -m open_solar.gefcom_point_weather "${geo_common[@]}" --phase "$phase" \
    --registration docs/protocols/gefcom_station_position.md --output "$RUN/station_position"
done
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_point_cfs "${geo_common[@]}" --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md --point-model "$RUN/station_position" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" \
    --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" --output "$RUN/cfs_shortwave"
done
python -m open_solar.gefcom_point_summary --root "$RUN/cfs_shortwave" \
  --csv "$RUN/cfs_official_months.csv" --json "$RUN/cfs_official_summary.json"
python -m open_solar.gefcom_point_summary --root "$RUN/cfs_shortwave" --branch delay_sensitivity \
  --csv "$RUN/cfs_delay_months.csv" --json "$RUN/cfs_delay_summary.json"
~~~
