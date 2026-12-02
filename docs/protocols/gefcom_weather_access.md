# GEFCom 原始区域天气和高频电表的获取状态

## 澳大利亚气象局 ACCESS-C 业务预报

2012 年的 APS0 每 12 小时起报，区域分辨率约 5 公里，原档记录逐小时预报至第 36 小时。2013 年 10 月 8 日正式升级到 APS1 后，悉尼和维州塔州区域都覆盖堪培拉。两区分辨率约 4 公里，每天四个起报。悉尼区公告的常规可用时间约为初始化后 3 小时 35 分钟。可按公告选出候选周期，再以每期原发布记录核验。同期平行预报和事后回算试验 `3003` 另有标识。[APS0 业务公告表 11](https://reg.bom.gov.au/australia/charts/bulletins/apob83.pdf#page=28) · [APS1 业务公告、区域与原档](https://reg.bom.gov.au/australia/charts/bulletins/apob99.pdf#page=20)

NCI 年报证实已接收自 2009 年起运行的原始业务资料，项目号为 `rr4`。公开目录未返回原文件，项目页要求登录。优先样本为 2014 年 5 月 4 日 06 UTC 的悉尼区 APS1 `F08–F32`。另一个 UTC 起报口径使用当天 18 UTC 的 `F06–F30`。地理窗口为 35–36°S、148.5–150°E，请保留总短波、可用的直射和散射短波、云量以及原始时效与发布信息。CSIRO 出版论文展示了当日 12 UTC 的真实维州塔州业务预报，可用该报文作为档案检索线索。[NCI 项目入口](https://my.nci.org.au/mancini/project/rr4) · [NCI 年报](https://nci.org.au/sites/default/files/annual-reports/2019-07/About%20Us_Annual%20Reports_2013-14.pdf#page=24) · [原始业务案例](https://www.publish.csiro.au/es/pdf/es18003#page=4)

## 其他预报路径

NOAA 0.5° GFS Grid 4 有覆盖原赛日期的三小时业务预报档案。2012 至 2014 年三个对应的公开对象样本无文件，可通过 NOAA 离线档案申请。另从公开的 NOAA GEFSv12 回算档获取了 12 条 2014 年原格式辐照与云量报文，并对 2012 年早期七个初始化周期解出了 126 个三小时变量窗口。文件生成于 2020 年，气象初始化截止与海温的可用证据范围不同，本项目将其作为天气诊断资料，正式成绩继续使用能核定当期可用性的来源。[NOAA 原始 GFS 档案](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast) · [GEFSv12 回算产品](https://registry.opendata.aws/noaa-gefs-reforecast/) · [初始化方案](https://www.emc.ncep.noaa.gov/gmb/wd20hg/Guan_GEFSv12_refcst_revision.pdf#page=7)

## 三座原站的高频监测

澳大利亚联邦、首都领地及 DataCite 的公开目录均未返回 `BMSOLx`、`NAMPVx`、`WOMPVx` 原始流，三个目录的太阳能正控查询各有结果。DOE/NREL PVDAQ 的 1,862 个站点全在北半球。最具体的路径仍是 CSIRO WERU/ASEFS WebbeR 中编号 641、642、643 的历史测量流。独立取得的 Alice Springs 实测有连续 135,409 个 15 分钟点，日期为 2016–2019 年，可用于其他光伏回测。原赛 15 分钟评分需要 2012–2014 年三座原站同期功率。[原站和仪表档案](gefcom_meter_origin.md) · [独立 Alice Springs 数据发布页](https://huggingface.co/datasets/yujiaA/AI-PVOD/tree/main)
