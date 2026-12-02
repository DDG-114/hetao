# GEFCom2014 光伏原始电表来源核查

## 场站对应关系

DTU 论文的原赛三站设备表、ANU 列出的 CSIRO WERU 设备标识、CSIRO 官方 WebbeR 历史目录及 ARENA 项目报告互相印证。以下对应关系来自场站地理与仪器资料，仍待原始电表序列与竞赛整点逐值复核。

| 原赛区域 | CSIRO WERU | WebbeR 原始数据标识 | 装机 | 名义采集间隔 | 目录首期 |
|---|---|---|---:|---:|---|
| Zone 1 | Black Mountain (641) | BMSOLx | 1,560 W | 1 秒 | 2012-04 |
| Zone 2 | Namadgi (642) | NAMPVx | 4,940 W | 1 秒 | 2011-11 |
| Zone 3 | Wombat Hill (643) | WOMPVx | 4,000 W | 1 秒 | 2011-11 |

Black Mountain 的坐标精确吻合，设备块数与装机吻合。Perry 和 Troccoli 报告的实验室高度 595 米与 DTU 相同，WebbeR 公开表另列 525 米。Namadgi 的 26 块 STP190S-24/Ad+ 和位置吻合，4,940 W 由 Engerer 论文表和 26 × 190 W 相互确认。ANU 会议表另写 2,940 W，倾角也记录为 25°，DTU 表为 35°。Namadgi (642) 的 WERU 小型监测阵列和同地学校屋顶 29,640 W 系统有各自记录。Wombat Hill 的名义坐标、4,000 W 容量、20 块 STP200-18/ud 模组及 21° 倾角吻合。两篇论文采用的方向符号需按各自定义解释。ARENA 结项报告确认 WERU 对这三站联合采集气象和光伏功率，用于 5 分钟至 3 小时预测。

- [DTU 论文表 1](https://backend.orbit.dtu.dk/ws/files/123681987/Golestaneh2016_1_.pdf#page=6)
- [ANU 论文表 1](https://openresearch-repository.anu.edu.au/server/api/core/bitstreams/3f2a7dde-9f0d-40aa-9727-5cbe0956fa35/content#page=7)
- [Engerer 博士论文的更正表](https://static1.squarespace.com/static/534cff75e4b0ce1c16de5321/t/55dbce1be4b054fd5fb4ef3f/1440468507324/Engerer_Nicholas_thesis_submitted_part2.pdf#page=53)
- [ARENA 项目报告](https://arena.gov.au/assets/2016/07/Aus-Solar-Energy-Forecasting-System-Final-Report.pdf#page=33)
- [Black Mountain 站 595 米、1.56 kW 的独立研究](https://www.sciencedirect.com/science/article/abs/pii/S0038092X15000067)
- [CSIRO 的 WebbeR 历史公开目录](https://web.archive.org/web/20140723223420id_/http://weru.csiro.au/public/)

## 原始文件获取状态

CSIRO 的公开目录保存了采集间隔和首期信息。原域名 weru.csiro.au 和使用条款列出的 weru.com.au 经公共 DNS 查询均返回 NXDOMAIN。Internet Archive 的 2014 目录入口成功返回；其三个场站目录的 2017 快照分别保存原站 HTTP 403；目录说明中写明的三个 `00DESCRIPTION.TXT` 回放均返回 404。历史的三个站点单独图表页面可访问，只包含 PNG，并无电表数值。域名全站成功抓取索引中也未检出对应三个场站目录内的数据文件。目前获得场站和采样证据，原始 2012–2014 小时以内实测功率仍待档案方提供，15 分钟打分尚缺真值。

- [BMSOLx 历史目录](https://web.archive.org/web/20170327071809id_/https://weru.csiro.au/public/BMSOLx/)
- [NAMPVx 历史目录](https://web.archive.org/web/20170327071811id_/https://weru.csiro.au/public/NAMPVx/)
- [WOMPVx 历史目录](https://web.archive.org/web/20170327071817id_/https://weru.csiro.au/public/WOMPVx/)
- [CSIRO 当前研究数据支持](https://research.csiro.au/dap/wp-content/uploads/sites/523/2024/02/1617372771.pdf#page=3)

申请资料的准确范围为 BMSOLx、NAMPVx、WOMPVx，从 2012 年 4 月至 2014 年 6 月（UTC 时区对齐时保留边界数据），精度 15 分钟或更高的实测 PV 功率、标识和单位、原记录时间的时区及夏令时、时间点与区间定义、坏值标记、逆变器与阵列变动记录及使用条件。取得数据后优先在较早训练期资料上核对逐点容量归一化与整点区间聚合，再在保留月份对照。

澳国立大学研究曾从 WERU 取得同站半小时平均功率。核查该论文公开附件，原件清单只有论文 PDF，提交附件为同一 PDF 和元数据。Research Data Australia 对三站标识、WERU 和项目名均返回零条。CSIRO 另有公开分钟级光伏资料，覆盖 2019–2020 年。[ANU 公开附件清单](https://openresearch-repository.anu.edu.au/server/api/core/bundles/cb35e320-1712-4508-9cba-049b437b41d0/bitstreams) · [CSIRO 对照数据](https://doi.org/10.25919/Y25Q-WT34)

### 历史网页归档核查

WebbeR 总目录有 2014、2015、2017 和 2018 年可查记录，能定位三座站的 1 秒采样路径。复查三个精确场站目录，2017 和 2018 年保存的响应为原站 HTTP 403。三个说明文件 `00DESCRIPTION.TXT` 的精确检索没有归档记录。独立 Arquivo.pt 查询也未找到三个场站目录。现有公开材料保留了采样及场站线索，原始功率仍需要 2012 年 4 月至 2014 年 6 月的同站导出。[WebbeR 2014 年公开目录存档](https://web.archive.org/web/20140723223420id_/http://weru.csiro.au/public/) · [Arquivo.pt](https://arquivo.pt/)


### 原始开放范围与历史账户

CSIRO 的 2014、2015 和 2018 首页回放均说明公开下载为部分站点的小时均值，更高频数据由 CSIRO 提供。2018 年的 WebbeR 说明另记载历史数据系统需管理员最终批准。公开表的 1 秒表示仪器的名义采集频率。2015 目录将 Black Mountain 高程列为 595 米。三站实时页只含自动刷新的图像，六份原图的生成时间均在 2017 年，无原始功率附件。因此，原赛同期高频复评仍需申请三个测量流的历史导出。[2014 官网原始开放说明](https://web.archive.org/web/20140516233327id_/http://weru.csiro.au/) · [2018 历史系统说明](https://web.archive.org/web/20180424195059id_/https://weru.csiro.au/webber.html)

学校服务器已执行验真程序，核对原赛 59,112 条小时标签，并用合成高频电表检验夏令时、缺测和单位折算。取得三个原始测量流后，先用源文件及元数据建立身份，再聚合成 15 分钟标签与原赛整点独立对照。[高频电表验真流程](gefcom_raw_meter/README.md)
