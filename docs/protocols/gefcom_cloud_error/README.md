# GEFCom 大幅功率误差回测

先按原训练段拟合高估、普通误差和低估的概率，再分三类估计修正幅度。大幅误差门槛取装机的 12% 和晴空归一化尺度的 40% 中较高者。比较使用相同业务输入的直接回归、按历史云况与预报分歧平衡训练权重的直接回归，以及用概率和条件幅度相乘的修正。晴空功率低于装机的 9% 时沿用堪培拉基线。概率评分采用事先固定的训练期事件频率作为对照。晴空归一化与概率后处理已有研究先例。[预登记](registration.json) · [太阳辐照概率后处理研究](https://doi.org/10.1016/j.solener.2021.03.023)

CFS 使用 12 小时可用缓冲，JMA 使用归档原件可用时刻，机场预报主回放为 60 分钟，敏感性回放为 180 分钟。原 45 组训练与验证断点、评分点、实测缺失掩码和两种日前时间规则均沿用原赛复盘。核查逐点重建业务 CFS 和 JMA 站点透过率、机场报文时钟、预报分歧状态及每类误差概率与幅度的组合。

## 原赛回测

| 评分项 | 主回放 | 较堪培拉基线的变化 | 延迟 180 分钟 |
| --- | ---: | ---: | ---: |
| UTC 第 4 小时 | 92.1053% | +0.0212 个百分点 | 92.1007% |
| UTC 日前 | 91.6894% | −0.0008 个百分点 | 91.6871% |
| 悉尼当地日前 | 91.4961% | +0.0183 个百分点 | 91.4788% |

15 个月中三项均为 0 个月达到 95%。独立核验通过 45 个冻结模型与 135 个预测产品。按上述顺序，白天大幅误差实际发生率为 4.91%、5.92%、6.37%，组合模型的平均概率为 0.34%、0.63%、0.57%。三类 Brier 分数分别为 0.09767、0.11677、0.12600，相对训练期固定频率的技巧分为 0.00035、−0.00053、−0.00325。大幅高估样本上，组合相对同输入直接回归的准确率分别变化 −0.1555、−0.0579、−0.2590 个百分点。训练残差基于同训练段已拟合的 CFS 前置模型，概率结果提示后续应使用逐期向前生成的训练残差。

## 复现

使用 Python 3.10 和 `open_solar/requirements.txt`。准备[区域修正实验](../gefcom_regional_residual/README.md)中的 `geo_common`、原赛数据、冻结堪培拉模型、CFS 和 JMA 数据及短波原件时钟回执。`RUN` 和 `WEATHER` 指向前置模型和天气目录，预登记与原冻结模型的签名保持一致。

~~~bash
set -e
repo="$(git rev-parse --show-toplevel)"
method="$repo/docs/protocols/gefcom_cloud_error"
regional="$repo/docs/protocols/gefcom_regional_residual"
shared="$repo/docs/protocols/gefcom_sydney_taf"
work="$RUN/gefcom_cloud_error_source"
study="$RUN/gefcom_cloud_error_study"
git -C "$repo" worktree add --detach "$work" 79e7ad4a821a45eb7cea927e1b2682075d10d5fe
cd "$work"
python -m pip install -r open_solar/requirements.txt
cp open_solar/gefcom_ir4.py open_solar/gefcom_cloud_error_run.py
cp "$method/cloud_error.py" open_solar/
git apply --unidiff-zero --check "$method/cloud_error_runner.patch" "$regional/signed_data_fingerprint.patch"
git apply --unidiff-zero "$method/cloud_error_runner.patch" "$regional/signed_data_fingerprint.patch"
cmp "$method/gefcom_cloud_error_run.py" open_solar/gefcom_cloud_error_run.py
PYTHONPATH="$work" python "$method/test_reproduction.py" -v
mkdir -p "$study"
cp "$method/registration.json" "$study/registration.json"
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_cloud_error_run "${geo_common[@]}" --flux-interval --phase "$phase" \
    --registration "$regional/cfs_shortwave_registration.md" --band-registration "$study/registration.json" \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --native-checks "$RUN/cfs_interval_native/native_interval_clocks.json" --canberra-taf "$WEATHER/YSCB_TAF" \
    --cloud-error-registration "$study/registration.json" --cloud-error-prior "$RUN/canberra_taf" \
    --output "$study/run"
done
for branch in official_rolling delay_sensitivity; do
  python -m open_solar.gefcom_point_summary --root "$study/run" --branch "$branch" \
    --csv "$study/$branch.csv" --json "$study/$branch.json"
done
printf '0\n' > "$study/run.exit"
PYTHONPATH="$work:$regional:$shared" python "$method/check_cloud_error.py" \
  --root "$study" --prior "$RUN/canberra_taf" --taf "$WEATHER/YSCB_TAF/canberra_taf.npz" \
  --cfs "$WEATHER/CFS_four/shortwave_cycles.npz" --jma "$WEATHER/JMA_operational/australia_six_hourly.npz" \
  --out "$study/paired"
~~~

[文件摘要](SHA256SUMS) · [三站数值天气复核依赖](../gefcom_regional_residual/paired_audit.py) · [机场报文复核依赖](../gefcom_sydney_taf/paired.py)
