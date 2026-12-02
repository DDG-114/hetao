# GEFCom CFSv2 短波窗口对齐

业务文件及变量时间序列均标记为瞬时量。原始多变量文件的逐点核对与六小时输入缓存一致。另用 Tumbarumba 地面辐照的同一批完整六小时实测区间检验时间口径，过去六小时结束时刻对齐与日周期更吻合。地面观测只用于独立辐照验证。

保留已冻结的 CFSv2 短波与站点物理基线。在相同气象周期中，以目标小时中点所在的六小时窗结束时刻取得短波及晴空短波，另按区间中心对透射率插值。把窗内透射率和已有晴空功率曲线相乘生成反演估计，增加前一周期的透射率变化。比较同规格有无窗口特征的回归器，在原任务验证期固定权重。主回放假定预报延时 12 小时。敏感性回放把新增窗口特征的可用延时设为 30 小时，保留与主回放相同的既有 12 小时对照和回归权重。原始电表和评分窗逐点复核。

沿用多周期短波实验的 `geo_common` 和已冻结站点、短波模型。用 ecCodes 从业务多变量文件核对原时效和时间序列的栅格数值。

~~~bash
python -m open_solar.cfs_interval_native_check "$RUN/cfs_interval_native" "$WEATHER/CFS_four/shortwave_cycles.npz"
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_ir4 "${geo_common[@]}" --flux-interval --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md \
    --band-registration docs/protocols/gefcom_cfs_interval.md \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --native-checks "$RUN/cfs_interval_native/native_interval_clocks.json" --output "$RUN/cfs_interval"
done
python -m open_solar.gefcom_point_summary --root "$RUN/cfs_interval" --csv "$RUN/interval_months.csv" --json "$RUN/interval_summary.json"
~~~
