# GEFCom 可见光云场回测

从千叶大学 CEReS 下载 MTSAT-2 可见光全圆盘快视图。沿用原红外档案的扫描时刻，在每天 21、23、00、02、05 UTC 选择堪培拉处太阳高度正弦不低于 0.08 的场景。以经纬线和完整原生 0.01° 格点核对绘图区，在三站周围裁成 0.075° 亮度网格。模型使用原显示亮度、区域均值与离散程度、邻近扫描变化和红外云移回推的上游亮度。亮度按原图编码使用，原生反照率只用于数值和空间核验。[千叶大学原档说明](https://www.cr.chiba-u.jp/japanese/database-himawari.html) · [JMA HRIT 档案](https://ds.data.jma.go.jp/mscweb/en/product/library_data.html)

由于镜像文件时间戳早于卫星扫描，用原始条带的时间核对 90 分钟最小观测延迟，另固定权重重放 180 分钟。第 4 小时仅使用相对于延迟仍在四小时内的场景。日前允许读取起报前已有的上一段白天云场，额外回溯上限为 28 小时。云移回推只用于原观测到目标不超过七小时的点。预测以同一原始电表和评分窗与冻结的 NOAA 短波方案逐点对齐。每个原赛任务先按训练期拟合有无可见光输入的同规格回归器，再按验证期固定权重。

## 复现

沿用多周期短波实验的 `geo_common` 参数及已训练并冻结的站点和短波模型。三个独立样本包含完整原生 VIS 文件及其同日同时间的官方显示图。

~~~bash
python -m open_solar.mtsat_visible --reference "$WEATHER/MTSAT/australia_ir1.npz" --output "$WEATHER/MTSAT_visible"
native="$RUN/vis_native"
mkdir -p "$native"
origin='ftp://mtsat.cr.chiba-u.ac.jp/pub/MTSAT-2/gridded_V2.0'
for stamp in 201204190032 201304010032 201403150032; do
  month=${stamp:0:6}
  image="MTSAT2-145E-${stamp}UTC-VIS.jpg"
  curl --fail --retry 2 "$origin/$month/$stamp.vis.tar.bz2" -o "$native/$stamp.vis.tar.bz2"
  curl --fail --retry 2 "$origin/quicklooks/$month/$image" -o "$native/$image"
done
python -m open_solar.check_mtsat_visible_native --folder "$native" --output "$native/native_checks.json"
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_ir4 "${geo_common[@]}" --band VIS --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md \
    --band-registration docs/protocols/gefcom_mtsat_visible.md \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --band-dataset "$WEATHER/MTSAT_visible/canberra_visible.npz" \
    --band-manifest "$WEATHER/MTSAT_visible/source.json" \
    --native-checks "$native/native_checks.json" --output "$RUN/mtsat_visible"
done
~~~
