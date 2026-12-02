# GEFCom 原始卫星云运动的电表回放

把较新的 12 UTC 原始风矢量接到 UTC 第 4 小时电表评分。固定 29 个原赛前开发日和每个原赛月的前三个周二，共 74 个原始天气周期。学校服务器重新解码了 24,831 条通过质量筛选的风矢量，核对原始报文字节和两种接收时钟。功率模型只用开发天气和赛前已经签发的任务 1 历史预测拟合，留出后半段的 297 个实测点验证，再冻结所选系数。[功率回放预登记](registration.md) · [原始报文和解码复现](acquisition/README.md)

赛前 26 个起报日的 351 个评分点拟合给出的单调订正系数为零，验证阶段同样冻结为零。回放覆盖完整的 15 个月和 32,697 个有电表的第 4 小时评分点。每个时钟独立检验全套四步预测和同站同点的原始电表，核验 45 份产品。下表的固定系数 1 是预先登记的诊断分支，原方案的输出由开发阶段冻结的系数决定。[独立核查](../../results/GEFCom原始云运动功率配对核查.json) · [逐站逐月结果](../../results/GEFCom原始云运动功率逐站逐月.csv)

| 回放 | 有风矢量和影像支持的实测评分点 | 冻结模型 | 固定系数 1 对照 |
|---|---:|---:|---:|
| 报文周期后 7 小时 | 1,097 | 92.1162% | 92.0333% |
| 报文周期后 12 小时 | 452 | 92.1162% | 92.0730% |
| 报文、影像和电表全链路延迟 | 452 | 92.1092% | 92.0733% |

主场景覆盖 3.36% 的评分点。以原实测将这些点误差全部置零，15 个月的事后上限也只有 **92.5168%**。该上限用于判断当前覆盖量能带来多大改善。两个报文时钟和全链路延迟的正式回放均为 0/15 个达标月。[全部评分点和同点支持子集](../../results/GEFCom原始云运动功率配对核查.json)

## 复现

`$RELEASE` 下保留已核对的原始竞赛附件、原预测、天气和归档校验清单。`$SNAPSHOT` 取 `$RELEASE/references/amv_power/prior_manifest.sha256`，`$DATA` 指原始竞赛附件的解压目录。以下命令把模型和逐点结果写到独立的 `$RUN/amv_power`。在同一个输出目录按顺序执行先拟合、后正式回放的两条命令。

~~~bash
wind="$RELEASE/inputs/weather/GDAS_MTSAT_AMV/power12"
reg=docs/protocols/gefcom_amv_power/registration.md
args=(--release "$RELEASE" --snapshot "$SNAPSHOT" --data "$DATA" --registration "$reg" --output "$RUN/amv_power")
python -m open_solar.gefcom_amv_power "${args[@]}" --phase fit \
  --winds "$wind/development_amv_winds.csv.gz" \
  --wind-sha 07facf903b1c8f84ad4b47c6063203741e3ed49db242ac24d6b8ebcb75591d4c
python -m open_solar.gefcom_amv_power "${args[@]}" --phase replay \
  --winds "$wind/formal_amv_winds.csv.gz" \
  --wind-sha a06fb85fd78c839930a8c71e00899fff2c9f4f71d453ab6253d74702f03ddf54
python -m open_solar.verify_amv_power --release "$RELEASE" --snapshot "$SNAPSHOT" \
  --result "$RUN/amv_power" --winds "$wind/formal_amv_winds.csv.gz" \
  --development "$wind/development_amv_winds.csv.gz" --registration "$reg" --output "$RUN/amv_power_audit"
~~~
