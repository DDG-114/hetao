# GEFCom2014 与 Stanford 原站功率覆盖

截至 2026 年 12 月 3 日，公开的 GEFCom2014 三站实测为小时分辨率，Stanford 2019 年原站分钟功率止于 10 月 27 日 09:00。公开资料复核的文件、来源和 SHA-256 见 [核查回执](receipts.json)。

## GEFCom2014

原赛 Solar V2 中每区有 19,704 条整点功率记录。独立核查的 ARENA 结项报告记录了三站所在的 Canberra 监测网，公开 PDF 无内嵌数据文件。NREL 与 CSIRO 的联合研究报告也无内嵌数据文件，报告第 25 页用于澳洲验证的实测为九座 BOM 站的太阳辐照度。WebbeR 同期说明将高于小时分辨率的历史资料交由 CSIRO 提供。[ARENA 项目报告](https://arena.gov.au/assets/2016/07/Aus-Solar-Energy-Forecasting-System-Final-Report.pdf#page=33) · [NREL 合作报告](https://docs.nlr.gov/docs/fy20osti/77091.pdf#page=25) · [WebbeR 开放说明](https://web.archive.org/web/20140516233327id_/http://weru.csiro.au/)

15 分钟复评需要 2012 年 4 月至 2014 年 6 月的三条原始功率流及其时钟、单位和质量标志。对应标识为 Black Mountain 641 / `BMSOLx`、Namadgi 642 / `NAMPVx` 和 Wombat Hill 643 / `WOMPVx`。[场站来源](../gefcom_meter_origin.md) · [原站电表验真](../gefcom_raw_meter/README.md)

## Stanford SKIPP’D

| 发布文件 | 核查范围 | 2019 年 11 月 / 12 月记录 |
| --- | --- | --- |
| Stanford SDR `2019_pv_raw.csv` | 同一 `Huang_E4102_kW` 通道共 431,041 个有限分钟功率值，首末时刻为 2019-01-01 00:00 和 2019-10-27 09:00，按 CSV 显示的 Stanford 本地时间 | 0 / 0 |
| Stanford SDR `times_trainval.npy`、`times_test.npy` | 官方处理版开发、测试索引分别有 349,372、14,003 个时间戳。最晚分别为 2019-10-26 17:59:20、2019-10-19 18:15:30，按 NPY 存储的无偏移时间 | 两个分组均为 0 / 0 |
| SolarBench `ground_no_sky_img` | 独立托管的公开 benchmark 衍生发行。两个 Parquet 分别有 349,372、14,003 个有限功率值，转回固定 PST（UTC−8）后，时间戳集合与官方 NPY 逐项一致 | 两个分组均为 0 / 0 |

原始 CSV 的 `Date` 不带偏移，2019 年 3 月 10 日跳过本地 02 时，现有回放按 `America/Los_Angeles` 解释。固定 PST 转换用于对照 SolarBench 的带时区字段与官方处理版 NPY。SolarBench 的 2026 年 10 月更新时间属于其仓库元数据。该次检查的 Stanford 原始资料只列公开 Version 1，其中 11、12 月归档是天图和视频。[Stanford 原始资料](https://purl.stanford.edu/jj716hx9049/version/1) · [官方处理版](https://purl.stanford.edu/dj417rh1007) · [SolarBench 核查提交](https://huggingface.co/datasets/solarbench/SKIPPD/tree/0bace3791604e6dbdd46e9f8e3f110e0d41b5aed)

11、12 月复评需要 Stanford Utility 在 Jen-Hsun Huang Engineering Center 的同一台 30.1 kW-DC 阵列电表的历史功率。后续研究将原设备及历史记录系统标为 PowerLogic ION7330 和 eDNA。该时段记录是否仍保留尚未确认。[数据作者说明](https://arxiv.org/pdf/2207.00913#page=4) · [设备来源](https://www.techscience.com/CMES/v145n3/64995/html)

## 复核原始 CSV

下列命令下载原 CSV，核对 SHA-256 并统计目标月份的有限功率行。官方时间索引与 SolarBench 两个 Parquet 的固定下载地址也列于回执。

```sh
meter_check_dir="$(mktemp -d)"
curl -fL 'https://stacks.stanford.edu/file/druid:jj716hx9049/2019_pv_raw.csv' \
  -o "$meter_check_dir/2019_pv_raw.csv"
python3 - "$meter_check_dir/2019_pv_raw.csv" <<'PY'
import csv
from collections import Counter
from hashlib import sha256
from math import isfinite
from pathlib import Path
import sys

path = Path(sys.argv[1])
assert sha256(path.read_bytes()).hexdigest() == "b7f39a4a50bf050427be54cc45dc09fb78652593577e27c33f7a26d0302e3157"
counts = Counter()
with path.open(newline="") as stream:
    power = csv.DictReader(stream)
    for row in power:
        if isfinite(float(row["Huang_E4102_kW"])):
            counts[row["Date"][:7]] += 1
assert sum(counts.values()) == 431041
print({month: counts[month] for month in ("2019-11", "2019-12")})
PY
```
