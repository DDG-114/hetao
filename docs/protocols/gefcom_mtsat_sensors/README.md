# GEFCom MTSAT 逐星校准

原赛期有两次换星。原始 HRIT 报文核验显示，2012 年 10 月 18 日及 2013 年 10 月 22 日均在 01:32 UTC 扫描使用东经 145° 的 MTSAT-2，02:30 UTC 扫描改为东经 140° 的 MTSAT-1R。2012 年 12 月 26 日及 2013 年 12 月 19 日的 01:30 和 02:32 UTC 扫描顺序相反。千叶大学目录中的旧文件名前缀覆盖两颗卫星，源导航和扫描时刻用于确认实际来源。[日本气象厅卫星排班](https://www.data.jma.go.jp/mscweb/en/operation/mtsat.html) · [千叶大学档案](https://www.cr.chiba-u.jp/databases/archive.html)

历史取图按名义时刻加 30 分钟估计最晚全盘扫描完成时间，再用 90 或 180 分钟接收缓冲。两支同规格残差模型都使用 IR1、IR4 和扩展可见光。共用校准在相同站点与太阳高度分组求稳健分位，逐星方案在同样分组额外按卫星求分位。每折只用截止前已可读的原始影像，权重只按原验证段冻结。堪培拉天气始终保留 60 分钟，CFS 始终保留 12 小时。可见光快视图以无物理单位的亮度处理。[预登记与精确选择规则](registration.json)

独立核查从 IR1 原始快视图重建三站的平滑序列，复算了 15 个训练截止时刻及 45 个冻结模型，并逐点验证 135 个预测产品。90 分钟回放的第 4 小时、UTC 日前和东澳当地日前为 92.0837%、91.6974% 和 91.4813%。在实际采用 MTSAT-1R 影像的白天，共用校准比逐星校准分别高 0.0104、0.0309 和 0.0161 个百分点。两种缓冲下，三项正式评分各有 0/15 个月达到 95%。[逐站逐月](../../results/GEFCom逐星校准逐站逐月.csv) · [配对核查](../../results/GEFCom逐星校准配对核查.json)

真实原始像元已验证可用同幅扫描文件自带的查找表。11 月的外部偏差拟合图在 12 月 5 日归档，用于事后诊断。不同日期的仪器带宽转换、原件定标与事后偏差修正各有证据链。[MTSAT-1R 原件定标](https://www.data.jma.go.jp/mscweb/en/operation/mt1r_hrit.html) · [MTSAT-2 原件定标](https://www.data.jma.go.jp/mscweb/en/oper/calibration/mt2/HRIT/mt2_hrit_20100315.html) · [11 月红外汇总拟合](https://www.data.jma.go.jp/mscweb/data/monitoring/gsics/ir/scat/scat_month_Mt1r_ir1_AirsIasi_201311.png)

## 复现

使用已核验的 IR4、扩展 VIS 晴空历史输入与学校交付中单列的三份原件回执。回执文件名列在 `registration.json` 中对应的源哈希下，文件为 `native_compare_edges.json`、`native_compare.json`、`backup_coverage_exact.json`。用以下命令创建独立目录，保持旧验证代码与旧模型摘要一致。

~~~bash
repo="$PWD"
method="$repo/docs/protocols/gefcom_mtsat_sensors"
work="$RUN/mtsat_sensor_source"
git worktree add --detach "$work" 591d1a8bfe16d83caaffef195618de8ac339e6fd
cp "$method/sensor_calibration.py" "$work/open_solar/"
cd "$work"
git apply --unidiff-zero "$method/spacecraft_runner.patch"
~~~

复用[多周期短波实验](../gefcom_cfs_shortwave.md)的 `geo_common` 和[堪培拉回测](../gefcom_canberra_taf.md)的源数据。下面使用原件校验目录 `$PROOFS`。

~~~bash
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_ir4 "${geo_common[@]}" --flux-interval --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md --band-registration "$method/registration.json" \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --native-checks "$RUN/cfs_interval_native/native_interval_clocks.json" \
    --canberra-taf "$WEATHER/YSCB_TAF" --sensor-registration "$method/registration.json" \
    --sensor-incumbent "$RUN/canberra_taf" --sensor-proofs "$PROOFS" \
    --sensor-ir4 "$WEATHER/MTSAT_IR4/canberra_brightness.npz" --sensor-ir4-manifest "$WEATHER/MTSAT_IR4/source.json" \
    --sensor-vis "$WEATHER/MTSAT_VISIBLE_EXTENDED/canberra_visible.npz" --sensor-vis-manifest "$WEATHER/MTSAT_VISIBLE_EXTENDED/source.json" \
    --output "$RUN/mtsat_sensor_study/run"
done
cp "$method/registration.json" "$RUN/mtsat_sensor_study/"
for branch in official_rolling delay_sensitivity; do
  python -m open_solar.gefcom_point_summary --root "$RUN/mtsat_sensor_study/run" --branch "$branch" \
    --csv "$RUN/mtsat_sensor_study/$branch.csv" --json "$RUN/mtsat_sensor_study/$branch.json"
done
PYTHONPATH="$work" python "$method/paired_audit.py" --root "$RUN/mtsat_sensor_study" \
  --prior "$RUN/canberra_taf" --canberra "$WEATHER/YSCB_TAF/canberra_taf.npz" \
  --ir1 "$WEATHER/MTSAT/australia_ir1.npz" --motion "$WEATHER/MTSAT/australia_motion.npz" \
  --ir4 "$WEATHER/MTSAT_IR4/canberra_brightness.npz" \
  --vis "$WEATHER/MTSAT_VISIBLE_EXTENDED/canberra_visible.npz" --out "$RUN/mtsat_sensor_study/paired"
~~~
