# GEFCom 堪培拉 GFS 云量取数复现

这里使用爱荷华州立大学 MTArchive 保存的历史 NCEP GFS 点位预报。站号为 `949260`，对应堪培拉机场 WMO 站号 94926。样本文件标注的模式格点为南纬 35.40°、东经 148.98°，以每个周期报文内坐标为准。原件首个时间戳标注初始化时间，后续每条记录标注预报有效时间及相对初始化的时效。已取得的周期从 0 至 180 小时每 3 小时一个预报点。[MTArchive 点位样本](https://mtarchive.geol.iastate.edu/2013/08/15/bufkit/00/gfs/gfs3_949260.buf) · [澳大利亚气象局站点说明](https://www.bom.gov.au/climate/change/map/stations/070014.shtml) · [IEM 的 BUFKIT 归档说明](https://mesonet.agron.iastate.edu/onsite/news.phtml?id=975)

## 日期、字段和可用时间

- 日期沿用前一轮卫星风的固定方案。开发期为 29 天，正式期为 2013 年 4 月至 2014 年 6 月每月前三个星期二，共 45 天。每个日期固定取 00 和 12 UTC。先完成开发期，再按每月第一个、第二个、第三个星期二分批获取正式期。最多两个并发，取数预算 480 秒。[原日期登记](../../gefcom_amv_power/acquisition/registration.json)
- 原报文含低、中、高云量 `LCLD`、`MCLD`、`HCLD`，近地面气温、露点、比湿及垂直温湿风廓线。目前的原件没有向下短波辐射和总云量字段。
- 每期采用静态档案 HTTP 的历史 `Last-Modified` 作为档案可用时间下界，保留模型初始化时间及周期后 6 小时、12 小时两个回放时钟。每种回放使用档案时间和对应延迟时间中较晚者。所有 148 份原件的档案时间均在初始化后 4.86 至 7.65 小时内。
- 148 份原件全部下载并逐份核验摘要。142 期通过字段校验，开发期 56/58 期，正式期 86/90 期。其余 6 期各有一个原始云量值为 101%，依照取数时的范围校验保留为回退。原始异常值、字段和预报时效见 `independent_audit.json`。

## 取数记录

| 文件 | 内容 |
| --- | --- |
| `registration.json` | 固定日期和周期、分批次序、请求预算、档案地址模板 |
| `development_cycle_index.csv`、`formal_cycle_index.csv` | 各周期实际地址、校验状态、原文件摘要和大小、报文日期及档案可用时间 |
| `acquisition.json` | 执行时间、各批次取得的周期数和两组独立封存记录摘要 |
| `independent_audit.json` | 原始报文复查结果、日期覆盖、档案延迟及异常云量 |

回放只对通过校验的周期使用天气数据。索引中的 `status=available` 和 `same_day_mtime_verified=True` 标明已通过检查的周期，`native_path` 为取数目录内相对路径。六个回退周期也有原件及摘要，异常状态保留在索引中。

## 离线核验和重建天气表

在 Python 3.9 或更新版本下运行，提供包含 `native/` 的已归档取数目录。程序按两份 CSV 索引读取原件，每份核对 SHA-256、周期、时效和云量范围，并在复现目录中生成两个天气表。生成的文件摘要可和既有封存目录的记录对照。

```bash
python replay_archived.py path/to/archived/power_pilot path/to/reproduction
```

用已有档案完整复核取数生成物时，可运行 `python audit_pilot.py path/to/archived/power_pilot`。它还会核对封存记录、档案时钟和固定日期成员。该方法需要取数目录内保存的完整凭据和天气表。

## 重新联网获取

从本说明目录运行以下命令。原始报文及逐期凭据写入新工作目录的 `power_pilot/` 下。

```bash
kit_dir="$PWD"
run_dir="$(mktemp -d)"
cp "$kit_dir/power_pilot.py" "$kit_dir/canberra_bufkit.py" "$run_dir/"
python "$run_dir/power_pilot.py" "$kit_dir/../../gefcom_amv_power/acquisition/registration.json"
```

独立的 ECMWF 向下短波候选及 UTC 与悉尼起报适配见单独的样本核验。[ECMWF 日累计辐射候选](ecmwf_daily_extension.md)
