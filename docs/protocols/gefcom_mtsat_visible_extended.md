# GEFCom 可见光观测时次扩展

使用首个原赛任务的训练截止 2012-11-06 00:00 UTC，以第 4 小时白天原始实测点的合法可见光覆盖数从原档候选时次挑选增量。并列时使用 180 分钟延迟覆盖，最多增加四个 UTC 小时。冻结的新增时次为 19、20 和 22 UTC，其余部分沿用上一轮。调度只考虑训练段可用时刻与实测是否存在，高低功率及测试期模型误差均不参与选择。

沿用 90 和 180 分钟起报前缓冲、站点裁剪、特征、模型规格和原始天气对照。已校验的五个原 UTC 时次按影像 SHA-256、像元和裁剪网格逐字节保留，仅补取缺失或新增时次。三个时域在原任务训练和验证段重新拟合并固定权重，固定后输出各任务测试段、15 个原赛月以及原赛月 180 分钟延迟回放。按同一实测和起报窗口逐点核对新旧预测及评分。

沿用[基础可见光复现](gefcom_mtsat_visible.md)的拟合、冻结、评分步骤，以新的目录保存同一批预测。以下命令从已经通过校验的五时次档案补采新增影像。

~~~bash
python -m open_solar.mtsat_visible --reference "$WEATHER/MTSAT/australia_ir1.npz" \
  --previous "$WEATHER/MTSAT_visible/canberra_visible.npz" \
  --utc-hours 0 2 5 19 20 21 22 23 --output "$WEATHER/MTSAT_visible_extended"
~~~

在基础复现命令中使用 `MTSAT_visible_extended` 的数据文件和清单，将 `--band-registration` 改为本说明，并用独立的 `$RUN/mtsat_visible_extended` 输出目录。
