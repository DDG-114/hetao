# GEFCom 悉尼机场来流条件回测

使用已冻结的堪培拉机场天气模型作为基线。悉尼机场从堪培拉看约在 51° 方位，距约 236 公里。逐小时只在堪培拉已发布的主预报风向为 35° 至不足 120°、与 51° 的夹角不超过 45°、风速至少 3 节、站点太阳高度大于零且悉尼有有效云况时使用悉尼特征。两站原报文按原文签发与归档中较晚的时间加 60 或 180 分钟可用。短波输入两次均保留原 12 小时延迟。[澳洲 TAF 格式](https://www.bom.gov.au/aviation/data/education/TAF_METAR_SPECI_reference_card.pdf) · [Ogimet 原档](https://ogimet.com/gettafor_help.phtml.en) · [原赛前训练段档案覆盖](../../results/GEFCom上游机场早期覆盖.json)

固定训练、验证、正式测试用的原任务区间。每折比较原堪培拉同规格回归和追加悉尼的回归，只在来流规则触发的点应用二者预测差。验证段必须有至少 24 个合格评分点与至少 8 个 UTC 目标日，才允许用事先登记的权重。其他点逐点还原冻结的堪培拉预测。正式主场景及延迟回放用同一冻结权重。逐点重建原报文时钟、风和太阳高度，核对原始实测和匹配基线。[预登记参数](registration.json) · [主回放](../../results/GEFCom悉尼来流原赛对照.json) · [延迟回放](../../results/GEFCom悉尼来流延迟对照.json) · [独立配对核查](../../results/GEFCom悉尼来流配对核查.json)

## 复现

在原实验入口 `bb45004` 创建独立工作目录。补丁生成学校服务器使用的完整运行器，既有发布版仍可按原始摘要复跑。已处理的悉尼业务天气文件包括 `sydney_taf.npz`、`source.json`、原始报文及其逐行文件。归档方式为保留 2012-03-26 至 2014-06-30 的原始报文，按源查询区间保留响应和 SHA-256，合并时保留一行原始表头。样本清单和收集程序可复核归档。将前期原件及其摘要按清单命名放入收集目录后运行收集程序。

~~~bash
repo="$PWD"
method="$repo/docs/protocols/gefcom_sydney_taf"
work="$RUN/sydney_source"
git worktree add --detach "$work" bb45004d62aeb004ff33ac6b9b50cdc69c984a50
cp "$work/open_solar/aus_taf.py" "$work/open_solar/aus_taf_stations.py"
cp "$method/conditional_sydney.py" "$work/open_solar/conditional_sydney.py"
cd "$work"
git apply --unidiff-zero "$method/conditional_runner.patch" "$method/station_decoder.patch"
native="$RUN/sydney_native"
mkdir -p "$native/taf_archive"
cp "$method/collection.json" "$native/"
cp open_solar/aus_taf_stations.py "$native/"
curl --fail --location \
  'https://www.ogimet.com/cgi-bin/gettafor?icao=YSSY&begin=201203260000&end=201211060000&lang=eng&header=yes' \
  --output "$native/yssy_20120326_20121106_early.ogimet"
sleep 22
python "$method/collect.py" "$native"
cp "$native/yssy_collection_receipt.json" "$native/sydney_yssy_20120326_20140630.ogimet" "$native/taf_archive/"
python -m open_solar.aus_taf_stations \
  "$native/taf_archive/sydney_yssy_20120326_20140630.ogimet" "$native/taf_archive" \
  --station YSSY --collection "$native/taf_archive/yssy_collection_receipt.json"
PYTHONPATH="$work/open_solar:$work" python "$method/verify_yssy.py" "$native"
~~~

沿用[多周期短波实验](../gefcom_cfs_shortwave.md)的 `geo_common` 和[堪培拉机场回测](../gefcom_canberra_taf.md)的 CFS 及塔台数据。使用独立核查生成的 `yssy_native_clocks.json` 作时钟凭证。

~~~bash
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_ir4 "${geo_common[@]}" --flux-interval --phase "$phase" \
    --registration docs/protocols/gefcom_cfs_shortwave.md --band-registration "$method/registration.json" \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --native-checks "$RUN/cfs_interval_native/native_interval_clocks.json" \
    --canberra-taf "$WEATHER/YSCB_TAF" --sydney-weather "$native/taf_archive" \
    --sydney-registration "$method/registration.json" --sydney-proof "$native/yssy_native_clocks.json" \
    --sydney-incumbent "$RUN/canberra_taf" --output "$RUN/sydney_study/run"
done
cp "$method/registration.json" "$RUN/sydney_study/registration.json"
for branch in official_rolling delay_sensitivity; do
  python -m open_solar.gefcom_point_summary --root "$RUN/sydney_study/run" --branch "$branch" \
    --csv "$RUN/sydney_study/$branch.csv" --json "$RUN/sydney_study/$branch.json"
done
PYTHONPATH="$work" python "$method/paired_audit.py" --root "$RUN/sydney_study" \
  --prior "$RUN/canberra_taf" --canberra "$WEATHER/YSCB_TAF" --sydney "$native/taf_archive" \
  --out "$RUN/sydney_study/paired"
~~~
