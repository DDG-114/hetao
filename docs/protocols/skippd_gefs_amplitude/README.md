# Stanford 日前低辐照幅度订正

按火花奖的 30.0 kW 口径，冻结订正把 9 月日前 RMSE 准确率由 **94.6733%** 提高到 **95.1414%**。10 月为 **95.7015%**。分数基于原始分钟电表形成的 4,164 个日前评分点。晚 60 分钟纳入 GEFS 的敏感性产生相同的逐点预测。11 月和 12 月有输出计划，电表没有有效实测。最新有实测的日前季度点从当地 2019-10-27 08:45 开始。[冻结规则](GEFS低辐照订正预登记.md)

| 产品 | 30.0 kW 9 月 | 30.0 kW 10 月 | 30.1 kW 9 月 | 30.1 kW 10 月 |
| --- | ---: | ---: | ---: | ---: |
| 15 分钟 | 97.2279% | 97.5662% | 97.2371% | 97.5743% |
| 第 4 小时 | 95.0061% | 96.0648% | 95.0227% | 96.0778% |
| 日前 D+1 | **95.1414%** | **95.7015%** | **95.1576%** | **95.7158%** |

开发期的四个顺推折共 219 日、21,024 点。既有七地 HRRR 物理对照为 91.3053%，单调订正为 91.8410%，直接混合未拟合的 GEFS 日辐照比为 91.5025%。38 个触发日有 31 个平方误差下降。7 月至 8 月 8 日未触发。常规验证的 35 日均有可用源，门限未触发，整体维持 95.7770%。

正式评分的提升来自一个有实测的触发日。9 月 18 日有 49 个白天点更新，日预测电量由 112.34 降至 88.19 kWh，实测 67.80 kWh。日门控原始辐照比为 0.593134，冻结映射到 0.361662。采用的 GEFS 对象最晚归档时刻（Last-Modified）为 04:45 UTC，起报时间为 06:45 UTC。短临和第 4 小时继续采用此前封存的模型，表内数据由相同分钟电表独立复算。[结果摘要](results/summary.json) · [NOAA GEFS 源](https://registry.opendata.aws/noaa-gefs/) · [SKIPP’D 数据论文](https://arxiv.org/abs/2207.00913)

## 复现

从仓库根目录运行，设置 `PYTHONPATH="$PWD"`，并进入本方法目录执行下列命令。使用原始 `2018_pv_raw.csv`、`2019_pv_raw.csv`，已核验的 GEFS 00 UTC 四成员档案，七地 HRRR 档案及对应的独立 GRIB 短波副本。使用西侧云掩膜／GEFS 时次原冻结结果及其延迟回放，原冻结数据文件由程序校验摘要。下面命令的输入路径可按本机准备目录设置。

```bash
python scripts/tail.py --raw "$DATA/skippd/raw_pv" --gefs "$WEATHER/GEFS_front" \
  --coast "$WEATHER/HRRR_coastal" --native-flux "$WEATHER/HRRR_coastal_flux" --output "$OUT/development"

for phase in pretest official; do
  python scripts/official_tail.py --phase "$phase" \
    --training "$OUT/development/development_daily_features.csv" \
    --training-receipt "$OUT/development/receipt.json" \
    --incumbent-freeze "$INCUMBENT/skippd_2019/d1/frozen.json" \
    --gefs "$WEATHER/GEFS_front/stanford_gefs_front.npz" --gefs-source "$WEATHER/GEFS_front/source.json" \
    --meter "$DATA/skippd/raw_pv/2019_pv_raw.csv" --pretest "$PRETEST/pretest.csv.gz" \
    --baseline "$INCUMBENT/skippd_2019/d1/test_predictions.csv.gz" \
    --delayed "$INCUMBENT/delay6/skippd_2019/d1/test_predictions.csv.gz" --output "$OUT/frozen_official"
done

python scripts/independent_verify.py --output "$OUT/frozen_official" --old "$INCUMBENT" \
  --raw "$DATA/skippd/raw_pv/2019_pv_raw.csv" --gefs "$WEATHER/GEFS_front/stanford_gefs_front.npz"
```

重建 `$PRETEST/pretest.csv.gz` 时调用 `replay.py`，继承原 GEFS 时次订正的参数，并用 `--frozen-model` 指定原模型目录。保存的验证重放脚本同时提供独立核对既有正式预测的途径。
