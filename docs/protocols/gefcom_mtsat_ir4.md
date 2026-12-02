# GEFCom 近红外云图复核

补充 MTSAT-2 IR4 近红外显示图。模型用同一站点、地面天气和原功率，比较有无第二个卫星波段。基线固定为已有三站点位和 NOAA 短波的预测。IR4 名义扫描时刻预留 90 分钟，另用同一模型重放 180 分钟。四幅完整原报文验证了实际扫描结束时刻与原始定标，裁剪显示图在装模时仍使用灰度单位。每个原赛任务先冻结验证选择，再导出任务测试月和 15 个原赛月。[千叶大学卫星档案](https://www.cr.chiba-u.jp/databases/archive.html) · [日本气象厅 MTSAT-2 通道资料](https://www.data.jma.go.jp/mscweb/data/monitoring/gsics/ir/techinfo_mt2.html)

沿用多周期短波实验里的 `geo_common`，以及已冻结的两套站点模型和短波模型。

~~~bash
python -m open_solar.mtsat_band --previous "$WEATHER/MTSAT" \
  --current "$WEATHER/MTSAT_multiband" --band IR4 --jobs 8
python -m open_solar.mtsat_band_check --folder "$RUN/mtsat_native_check"
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_ir4 "${geo_common[@]}" --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md \
    --band-registration docs/protocols/gefcom_mtsat_ir4.md \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --band-dataset "$WEATHER/MTSAT_multiband/IR4/canberra_brightness.npz" \
    --band-manifest "$WEATHER/MTSAT_multiband/IR4/source.json" \
    --native-checks "$RUN/mtsat_native_check/native_checks.json" --output "$RUN/mtsat_ir4"
done
~~~
