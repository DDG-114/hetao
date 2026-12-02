# GEFCom 12 UTC 卫星风矢量获取与复现

从 UCAR 的 NOAA GDAS 业务 PREPBUFR 原档中读取日本气象厅 MTSAT-1R／MTSAT-2 的第 105 类卫星风矢量报文。固定使用 12 UTC 周期，保留 800 公里内质量标记 `WQM ≤ 2` 的原始东西风、南北风、位置、气压、通道和观测时间。汇总表按距堪培拉 350、500、800 公里和三个气压层统计。获取、解码和核验脚本只读取天气档案。

## 固定样本和时间口径

- 开发组 A 共 29 天。复用上一轮已核验的 16 天，加上 2013 年 1 月 3 日至 3 月 28 日的 13 个星期四。
- 正式组 B 共 45 天。选取 2013 年 4 月至 2014 年 6 月各月的前三个星期二。先完成 A，再按每月第一、第二、第三个星期二分批取数。最多同时运行两个请求，总取数预算为 720 秒。未取得或核验失败的已登记日期按回退处理。实际取得 74 个周期，没有登记日期缺失。
- 用报文中的 `DHR` 记录相对周期的观测时差。历史逐条发布时刻未在原件中记录。回放假设分别用周期后 7 小时和 12 小时模拟可用时间。12 UTC 周期在前一种假设下于同日 19 UTC 可用，在后一种假设下于次日 00 UTC 可用。当天 23 UTC 发报只纳入前一种假设下满足源校验的资料。

## 提取记录

| 文件 | 内容 |
| --- | --- |
| `registration.json` | 取数前固定的日期、顺序、预算及回放时钟 |
| `acquisition.json` | 74 个周期、每个原件的公开地址、选取范围、原始字节摘要和执行结果 |
| `cycle_index.csv` | 日期分组、源核验状态和两种回放时钟下的可用性 |
| `features_receipt.json` | 统一天气表摘要、选择规则及各周期的行数 |
| `development_receipt.json`、`formal_receipt.json` | A、B 单独封存的成员、报文摘要、缺失项及天气表 SHA-256 |
| `verification.json` | 原始范围、报文位置、输出表、日期成员和独立核验摘要 |

全部新下载只取原文件中必要的字节范围。来源文件仍可按 `acquisition.json` 中的公开 URL 和字节位置定位。获取脚本保留原始文件中的字典与第 105 类报文段，并校验该段周围的类别顺序。独立核验程序从保留字节重组片段，重新读取每条风矢量并复算汇总。58 个新周期总计取回 744,849,408 字节，完整原件合计 2,079,580,272 字节。[UCAR 六小时原始业务文件目录](https://gdex.ucar.edu/datasets/d337000/filelist/4/) · [NOAA GDAS 数据截止时间](https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gfs/documentation_spectralgfs.php)

## 用已归档的原始字节离线重跑

复现需要实验保留的 `cycles` 目录。每个 `cycles/YYYYMMDD/` 下保存 `satwnd.bufr`、`original_prefix.bin`、`original_span.bin`、`frame_offsets.json`、`receipt.json`。把整份归档复制或挂载到专用工作目录，保留每个日期的五个文件。若归档用链接复用更早的日期，应确保工作环境能解析这些链接。仓库只提供代码和取数凭据。

在装好 Python 3.12、`earth2bufr==0.1.1` 和 `pyarrow==26.0.1` 的环境中，从本说明所在目录运行下面的命令。把两个示例目录名替换成实际位置。

```bash
kit_dir="$PWD"
work_dir="path/to/reproduction-workdir"
archive_dir="path/to/archived-native-bits"
mkdir -p "$work_dir"
cp "$kit_dir"/*.py "$kit_dir/registration.json" "$kit_dir/acquisition.json" "$work_dir/"
ln -s "$(cd "$archive_dir" && pwd)/cycles" "$work_dir/cycles"
cd "$work_dir"
python aggregate_amv.py
python seal_development_amv.py
python seal_formal_amv.py
python audit_amv.py
```

上述四个步骤只使用工作目录里的已归档资料。第三个命令生成 `formal_amv_winds.csv.gz`，第四个命令用原始报文重新核验输出。可用 `sha256sum` 对照本套 `features_receipt.json`、`development_receipt.json` 和 `formal_receipt.json` 中的摘要。核验结果应为 74 个周期、24,831 条源观测，其中开发组 9,122 条，正式组 15,709 条。

`acquire_amv.py` 是实际用于联网获取的脚本，用来追溯源文件、选取区间和两路并发限制。离线复现不调用该脚本。联网运行时会重新使用 `registration.json` 内指定的相对目录及校验摘要，复用先前已核验摘要的 16 个周期。
