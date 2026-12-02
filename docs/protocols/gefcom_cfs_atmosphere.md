# GEFCom 同周期长波与整层水汽

在 CFSv2 短波和六小时窗口对齐的基础上，加入同一业务周期的地表向下长波、晴空向下长波和整层可降水量。站点周围网格按距离加权。全天天空与晴空长波之差用于描述云层对地面长波的增强，另保留空间离散程度和前一周期的修订。长波按包含目标的六小时窗结束时刻取值。可降水量在同一周期包住目标中点的两个有效时刻间线性插值。

同规格对照保留短波窗口特征。各任务只用各自的训练和验证段拟合并冻结权重。主回放自天气初始化预留 12 小时，敏感性回放将天气窗口和三项新特征延后至 30 小时，保留原 12 小时短波基线和冻结权重。历史实际接收时刻用上述延时假设表示。按相同起报、评分窗和原始电表逐点核对。[NOAA CFS 变量表](https://www.nco.ncep.noaa.gov/pmb/products/cfs/) · [NOAA 业务档案](https://www.ncei.noaa.gov/products/weather-climate-models/climate-forecast-system)

沿用多周期短波实验的 `geo_common`，以及已冻结位置和短波模型。`$RUN/cfs_interval_native` 包含[短波窗口实验](gefcom_cfs_interval.md)使用的原始多变量 GRIB2 文件和时间回执。

~~~bash
python -m open_solar.cfs_atmosphere --shortwave "$WEATHER/CFS_four/shortwave_cycles.npz" \
  --output "$WEATHER/CFS_atmosphere"
python -m open_solar.cfs_atmosphere_check --raw-folder "$RUN/cfs_interval_native" \
  --native-clock-proof "$RUN/cfs_interval_native/native_interval_clocks.json" \
  --archive "$WEATHER/CFS_atmosphere/cfs_atmosphere.npz" --output "$RUN/cfs_atmosphere_checks.json"
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_ir4 "${geo_common[@]}" --flux-interval --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md \
    --band-registration docs/protocols/gefcom_cfs_atmosphere.md \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --native-checks "$RUN/cfs_interval_native/native_interval_clocks.json" \
    --atmosphere-dataset "$WEATHER/CFS_atmosphere/cfs_atmosphere.npz" \
    --atmosphere-manifest "$WEATHER/CFS_atmosphere/source.json" \
    --atmosphere-checks "$RUN/cfs_atmosphere_checks.json" --output "$RUN/cfs_atmosphere"
done
~~~
