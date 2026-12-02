# GEFCom 同期 MTSAT 云运动原始报文

从美国 NCEP 当时的 GDAS 业务归档取得 2013 年 11 月 14 日 06 UTC 的完整 PREPBUFR 报文，共 29,187,728 字节。报文内嵌字典标识卫星风字段。用原始观测 U/V、观测时间和质量标记筛选 MTSAT-1R 的 17 条堪培拉机场 350 公里内风矢量，其中 11 条质量标记达到 WQM ≤ 2。最近一条合格记录在 255.8 公里外。质量合格的最近红外云漂移观测距堪培拉机场 315.4 公里。原件和 118,782 字节的报文子集已在学校服务器独立解码，输出摘要及报文子集逐字节一致。[解码证据](canberra_mtsat_amv_20131114_06.json) · [UCAR 归档，CC BY 4.0](https://gdex.ucar.edu/datasets/d337000/) · [日本气象厅 MTSAT 云运动算法](https://www.data.jma.go.jp/mscweb/technotes/msctechrep54-1.pdf)

报文有观测实时时刻。回放先按 NCEP 的业务收数截止时钟，加上 1 小时缓冲，假设周期后 7 小时才能使用该文件。按此口径，06 UTC 样本在 13 UTC 可用，晚于 11 月悉尼 23:00 起报对应的 12 UTC。已按字节范围核实同日 00 UTC 原件的头信息。优先检验起报前上游云团移动的覆盖，再按正式回放规则验证精度。[GDAS 收数时钟](https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gfs/documentation_spectralgfs.php) · [00 UTC 原件时刻](gdasp_2013111400_data_range.json)

英国气象局的 2013 年 25 公里业务预报已定位到精确原文件，目录公开，读取文件需档案账号。其云量和地面短波的原始字段与时效在拿到文件后按实际报文核验。[CEDA 数据记录](https://catalogue.ceda.ac.uk/uuid/0e55be836171e0d0a931f19f2b77c528/) · [原件访问回执](original_asset_access.json)

## 原赛前四个固定周期

从 2013 年 3 月每隔一周的四个 00 UTC 周期获取原件，确认使用 MTSAT-2。按周期后 7 小时假设，四个周期均在悉尼当地 18:00 可用。下表为 WQM ≤ 2 的去重矢量条数，中心为堪培拉机场，三列依次是红外、可见光和水汽。日间云漂移输入需要处理单波段间歇缺测。[四周期完整来源与计数回执](amv_pretest_march2013.json)

| UTC 日期 | 350 公里 IR / VIS / WV | 500 公里 IR / VIS / WV |
|---|---:|---:|
| 2013-03-05 | 0 / 39 / 4 | 0 / 121 / 4 |
| 2013-03-12 | 0 / 13 / 16 | 0 / 47 / 25 |
| 2013-03-19 | 0 / 6 / 17 | 0 / 24 / 33 |
| 2013-03-26 | 84 / 0 / 93 | 158 / 2 / 179 |

## 复现 06 UTC 样本

在 Python 3.12 环境运行。下载脚本按 HTTP 206 区间保存原始字节，完整文件须通过下方哈希校验才能解码。报文内嵌解码所需字典。[原件字节范围回执](prepbufr_range_receipts.json)

~~~bash
fixture=docs/protocols/gefcom_gdas_amv
work=$(mktemp -d)
python3.12 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install earth2bufr==0.1.1 pyarrow==26.0.1
cp "$fixture"/{download_prepbufr,extract_mtsat_amv}.py "$work/"
(
  cd "$work"
  venv/bin/python download_prepbufr.py
  printf '%s  %s\n' 4095d587f1a4e040545a3a5640c598d38c8edc6a95a24b2fd9fb3cac26a1ec1a prepbufr.gdas.2013111406.nr | shasum -a 256 -c
  venv/bin/python extract_mtsat_amv.py
  printf '%s  %s\n' 52aeaa756d67d9a0e1bd9e7d6d384b58ceb5c23088cbe951fe05f11692b07415 canberra_mtsat_amv_native_messages.bufr | shasum -a 256 -c
)
cmp "$fixture/canberra_mtsat_amv_20131114_06.json" "$work/canberra_mtsat_amv_20131114_06.json"
~~~

复查四个 00 UTC 周期时，将已归档的原件放入 `$DATA`，使用同一 Python 3.12 环境。从公开回执先校验四个原件的完整 SHA-256，再按 BUFR 中的时刻、质量和距离逐条重新计数。

~~~bash
PYTHONPATH="$fixture" "$work/venv/bin/python" - "$fixture/amv_pretest_march2013.json" "$DATA" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
from check_amv_coverage import check_coverage

receipt = json.loads(Path(sys.argv[1]).read_text())
for case in receipt["outcomes"]:
    path = Path(sys.argv[2]) / case["file"]
    assert sha256(path.read_bytes()).hexdigest() == case["source"]["original_sha256"], path
    observations = json.loads(json.dumps(check_coverage(path, case["date"])))
    assert observations == case["observations"], path
    print(path.name, case["observations"]["wqm_le2_by_radius_km_and_channel"])
PY
~~~
