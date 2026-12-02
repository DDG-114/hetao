# Stanford 日前白天低出力风险

在本轮训练前固定方法。预测时刻为当地前一日 23:45。白天窗口按七个已登记的当地时段，用固定晴空振幅作权重。将实际出力相对于晴空振幅低于 50% 或 72% 定义为两个风险事件。在训练日期上学习事件概率。输入包括已发布的常规天气预报、前夜业务天气讨论的冷锋、降雨、晴空和时段词组，以及已有卫星上游云场。词组和阈值用于所有日期。已有卫星只使用至少提前 45 分钟和 165 分钟可取得的报文。

另一组再加入 HRRR 00 UTC 原始业务预报中的小时降水、组合反射率、中云、高云和露点。按同一起报周期的目标小时读取，小时降水用其原累积区间结束时刻。主回放预留 4 小时，另用 6 小时回放。个别新天气字段缺失时仍可使用已有天气、卫星与业务讨论输入。

候选包括按天气风险连续压低明显高于阴天出力的区域，以及仅在较高风险时调整的方案。模型在 2018 年 8 月起到 2019 年训练段拟合。按原验证段的最低月 RMSE 准确率、月均 RMSE 准确率依次选择，允许保留原七地辐射和天气讨论。验证表和模型在测试前存档。完整产品每天输出 288 点，前 96 点参与评分，沿用已经多轮诊断的相同测试日期。逐点复核气象时间、功率真值、上游预测和模型数量。

在原单向降幅实验之后，增加同规格天气概率对照，使用同一批训练日期和标签。根据加入天气讨论、卫星或 HRRR 后的风险概率变化修正功率，允许在新增信息降低风险时上调。概率差的两个固定权重沿用相同验证选择，测试成绩单独保存。

加入独立的 NOAA GEFS 对照时，固定先前登记的 00 UTC 周期、第 12、18、24 和 30 小时时效。成员须在起报前已有原始对象的上传时刻，另加 60 分钟延迟重放。三项气象预报保留原六小时时段，按场站、海上和西北上游计算成员均值和离散度。分别比较仅加 GEFS 与同用 HRRR 的输入。

另按六小时原区间的晴空太阳辐射归一化 GEFS 地面短波，和已有区域短波透射率做差。成员离散度大时降低权重。直接辐射修正作为独立候选，参数由原验证段按同样规则固定。

另做风险强度校准。每个白天窗口在训练段估计三档出力比例的均值，以 25 个等权历史样本的强度向各档全日均值收缩。用已选定区间的均值差，把两个模型对低出力风险概率的修订换算为功率修正。原固定幅度法继续作为验证候选，门槛和训练日期沿用原方案。

沿用综合说明中相似日和前夜卫星一节已准备的 `common` 参数与 GOES 目录。

~~~bash
python -m open_solar.hrrr_front --output "$WEATHER/HRRR_front"
python -m open_solar.hrrr_front_check --folder "$WEATHER/HRRR_front" --output "$RUN/hrrr_front_checks.json"
python -m open_solar.gefs_front --output "$WEATHER/GEFS_front"
python -m open_solar.gefs_front_pilot --output "$RUN/gefs_front_originals.json"
python -m open_solar.verify_gefs_front "$WEATHER/GEFS_front" "$RUN/gefs_front_originals.json" "$RUN/gefs_front_checks.json"

for phase in fit test delay; do
  python -m open_solar.front_risk "${common[@]}" --phase "$phase" \
    --satellites "$WEATHER/GOES16/stanford_goes16_daily.json" \
    --front-registration docs/protocols/skippd_front_risk.md \
    --gefs "$WEATHER/GEFS_front/stanford_gefs_front.npz" --gefs-source "$WEATHER/GEFS_front/source.json" \
    --calibrate-risk-effect --output "$RUN/front_gefs_calibrated"
done
~~~

HRRR 分支传入 `--frontal` 和 `--frontal-source`，分别指定 HRRR 锋面数组与来源记录。两组变量可同时传入。固定风险幅度方案省略 `--calibrate-risk-effect`，每个候选使用新的输出目录。
