# GEFCom 堪培拉三站区域修正

对三座光伏站同一起报和目标小时的 CFS、JMA 及堪培拉机场预报做区域汇总，学习共同晴空归一化残差，再为各站拟合偏差。动态方案按太阳高度分组，用每折训练期的天气分位描述预报分歧。区域汇总始终使用完整天气网格，训练标签使用截止前已观察的电表记录。每折按原验证段冻结候选及权重，再复算 15 个原赛月的 UTC 第 4 小时、UTC 日前和澳洲东部当地日前。[预登记](registration.json)

使用原冻结堪培拉机场实验对照。主回放让机场预报延迟 60 分钟，敏感性回放延迟 180 分钟，两组 CFS 均保留 12 小时缓冲。独立核验逐点对齐原赛实测和对照预测，从存档报文复核机场有效窗，并重建 CFS、JMA 站点透过率及三站汇总。

## 复现

使用 Python 3.10 和 `open_solar/requirements.txt`。准备原赛分月目录、[多周期短波实验](../gefcom_cfs_shortwave.md)的 `geo_common` 与冻结模型、[短波窗口原件核查](../gefcom_cfs_interval.md)和[堪培拉机场基线](../gefcom_canberra_taf.md)的源报文及训练和三个评分分支。`RUN` 和 `WEATHER` 分别指向已准备的前置结果及天气目录。使用冻结模型时保留其原始输入摘要和文件结构。`cfs_shortwave_registration.md` 是原签名使用的短波预登记。

~~~bash
set -e
repo="$(git rev-parse --show-toplevel)"
method="$repo/docs/protocols/gefcom_regional_residual"
shared="$repo/docs/protocols/gefcom_sydney_taf"
work="$RUN/gefcom_regional_source"
study="$RUN/gefcom_regional_study"
git -C "$repo" worktree add --detach "$work" 79e7ad4a821a45eb7cea927e1b2682075d10d5fe
cd "$work"
python -m pip install -r open_solar/requirements.txt
cp open_solar/gefcom_ir4.py open_solar/gefcom_regional_residual_run.py
cp "$method/regional_residual.py" open_solar/
git apply --unidiff-zero --check "$method/regional_runner.patch" "$method/signed_data_fingerprint.patch"
git apply --unidiff-zero "$method/regional_runner.patch" "$method/signed_data_fingerprint.patch"
cmp "$method/gefcom_regional_residual_run.py" open_solar/gefcom_regional_residual_run.py
PYTHONPATH="$work:$shared" python "$method/test_reproduction.py" -v
~~~

`geo_common` 沿用短波实验的参数名。为保持前置摘要，按原冻结归档设置其中的注册文件路径。下列命令将 `RUN` 中的已冻结模型作为输入，并把新输出写入 `study`。

~~~bash
mkdir -p "$study"
cp "$method/registration.json" "$study/registration.json"
for phase in fit seal test official delay; do
  python -m open_solar.gefcom_regional_residual_run "${geo_common[@]}" --flux-interval --phase "$phase" \
    --registration "$method/cfs_shortwave_registration.md" --band-registration "$study/registration.json" \
    --point-model "$RUN/station_position" --cfs-model "$RUN/cfs_shortwave" \
    --flux-dataset "$WEATHER/CFS_four/shortwave_cycles.npz" --flux-manifest "$WEATHER/CFS_four/shortwave_source.json" \
    --native-checks "$RUN/cfs_interval_native/native_interval_clocks.json" --canberra-taf "$WEATHER/YSCB_TAF" \
    --regional-residual-registration "$study/registration.json" --regional-residual-prior "$RUN/canberra_taf" \
    --output "$study/run"
done
for branch in official_rolling delay_sensitivity; do
  python -m open_solar.gefcom_point_summary --root "$study/run" --branch "$branch" \
    --csv "$study/$branch.csv" --json "$study/$branch.json"
done
printf '0\n' > "$study/run.exit"
PYTHONPATH="$work:$shared" python "$method/paired_audit.py" \
  --root "$study" --prior "$RUN/canberra_taf" --taf "$WEATHER/YSCB_TAF/canberra_taf.npz" \
  --cfs "$WEATHER/CFS_four/shortwave_cycles.npz" --jma "$WEATHER/JMA_operational/australia_six_hourly.npz" \
  --out "$study/paired"
~~~

补丁会还原原训练签名使用的 `data.py` 注释字节。运行器与学校回放用的原件字节一致。独立核验沿用[同源配对工具](../gefcom_sydney_taf/paired.py)，其 SHA-256 为 `841b452deb0a5bdf78660f4d57e7ddd1f2e8991b842393183ff01ff36467b78f`。[文件摘要](SHA256SUMS)
