# GEFCom 卫星辐照的事后误差诊断

从 NSRDB Himawari 7 PSM v3.1.1 的公开年度 HDF5 文件提取三个论文站点最近格点。档案 4 公里、30 分钟。取值点到站点距离为 1.35、0.68 和 2.06 公里。三个年份的截止和起始时刻逐点对齐为 UTC。源记录保留物件 ETag、大小、归档时间、已读取的字节范围及摘要。每个变量再单独核对首、中、末三个原值。样本字段为水平总辐照 GHI、直射法向 DNI、散射水平 DHI 和填补标记。[NSRDB 原档](https://registry.opendata.aws/nrel-pds-nsrdb/) · [Himawari 2011–2015 产品说明](https://developer.nlr.gov/docs/solar/nsrdb/himawari7-download/) · [原生瞬时值的时间定义](https://samrepo.nlr.gov/help/pv_location_and_resource.html)

用目标小时开始、中点和结束三个瞬时辐照做梯形积分。依据原站点方位和倾角比较三种推算。第一种只使用 GHI 并用 Erbs 分解推算直接和散射辐照，第二种用原档 GHI、DNI、DHI 计算倾斜面辐照，第三种在该物理模型上按站做带正则项的回归。拟合只读各任务已冻结训练截止前结束的实测，用同一批正式评分点对照既有堪培拉方案。目标小时辐照用于事后误差诊断，正式预测仍在起报前固定输入。

同期 Canberra ACDB 小时样本使用固定 UTC+10，记录时间表示辐照小时窗中心。对相邻两个中心作平均来对齐整小时，作为不同处理流程的辐照核查。两套辐照产品均依赖卫星源。转换成同一时间轴后，4,064 个有日照的共同小时的 GHI 相关为 0.876，RMSE 为 147.96 W/m²。[Canberra 样本发布与格式](https://exemplary.com.au/solar-climate-data.php) · [ACDB 记录时间说明](https://exemplary.com.au/information/FAQ.php)

日本气象厅记录 2013 年 10 月 22 日到 12 月 19 日由 MTSAT-1R 接替。剔除切换日期本身作分组。在此段的 4,086 个正式第 4 小时实测点上，NSRDB 三分量的几何校准诊断为 83.89%，已发布模型为 92.23%。同期 3,919 个评分点参与的三个 NSRDB 时刻均无填补标记。其余日期两者分别为 91.95% 与 91.91%。以全部 15 月同权计，几何诊断为 90.99%，已发布模型为 92.08%。按卫星交接前后的差异仅能定位异常日期，完整的原因归属还需核对当期原影像、定标和产品处理链。[JMA 业务卫星排班](https://www.data.jma.go.jp/mscweb/en/operation/mtsat.html) · [主结果与分段诊断](../../results/GEFCom卫星辐照事后诊断.json)

## 复现

代码依赖项目已有 NumPy、Pandas、SciPy、scikit-learn 和 Requests，远程 HDF5 部分还需 `h5py`。读取大型年度 HDF5 时只获取小型区域切片，无需下载整年文件。以已核验的公开数据运行目录和已准备的堪培拉正式回放为输入。

~~~bash
method="$PWD/docs/protocols/gefcom_nsrdb_diagnostic"
for year in 2012 2013 2014; do
  python "$method/nsrdb_himawari7.py" --year "$year" --output "$WEATHER/NSRDB_Himawari7"
done
curl --fail --location 'https://exemplary.com.au/download/data/RTYs.zip' --output "$WEATHER/canberra_RTYs.zip"
PYTHONPATH="$PWD" python "$method/gefcom_nsrdb_diagnostic.py" --root "$DELIVERY" \
  --radiation "$WEATHER/NSRDB_Himawari7" --acdb "$WEATHER/canberra_RTYs.zip" --output "$RUN/nsrdb_diagnosis"
~~~
