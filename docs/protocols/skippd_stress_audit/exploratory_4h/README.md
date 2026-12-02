# Stanford 第 4 小时双延迟探索回放

**正式基准继续沿用原模型。** 在 30.0 kW 口径下，探索候选使用 15 分钟和 60 分钟电表延迟时，9、10 月均达到 95%。60 分钟延迟下最弱月份较原模型低 0.00413 个百分点，两种延迟的两月等权成绩均下降。[独立核分回执](receipts/independent_comparison.json)

| 输入电表延迟 | 9 月 RMSE 准确率 | 10 月 RMSE 准确率 | 两月等权 |
| --- | ---: | ---: | ---: |
| 原正式模型 | 95.00607% | 96.06475% | 95.53541% |
| 15 分钟探索候选 | 95.01027% | 95.98979% | 95.50003% |
| 60 分钟探索候选 | 95.00194% | 95.98333% | 95.49263% |

两月分别有 6,650 和 10,128 个评分点。每次起报仍输出 16 点，只评第 13–16 点，原始缺测掩码保持一致。每个完成的历史目标区间仅取最晚起报的第 13–16 步预测误差。该误差须在目标结束并经过电表延迟后才能用于订正，夜间及历史点不足时沿用原预测。11、12 月的同一电表在该归档中没有可评分实测。[回放回执](receipts/replay_receipt.json) · [原始电表覆盖](../../gefcom_stanford_meter_release/README.md)

## 如何冻结

先前的严格登记要求各验证月均不得下降。12 个候选均未通过。单独的探索比较仅使用这 12 个已保存的开发结果，要求两种延迟下的两个验证月均至少 95%，且各延迟的最弱月至少提高 0.025 个百分点。两种延迟中较小的改善决定排序，同分依次优先较小权重和较短窗口。最终冻结 180 分钟窗口、0.5 权重和 1.974047 kW 的历史误差裁剪上限。8 月后段由 95.99980% 变为 95.86751% / 95.90107%，9 月前段由 95.54421% 提高到 95.71386% / 95.71456%，分别对应 15 和 60 分钟延迟。配置冻结后才打开本次正式回放的逐点文件。[严格登记](registration_strict.md) · [探索登记](registration_exploratory.md) · [开发回执](receipts/development.json) · [冻结回执](receipts/exploratory_freeze.json)

## 复现

在本目录用 Python 3.10 或更新版本执行。准备封存交付目录原结构和证据文件校验清单、Stanford 原始分钟功率 CSV，以及与同目录冻结清单配套的第 4 小时验证预测。验证文件的摘要和日期范围见 [4 小时验证回执](../validation_4h_receipt.json)。下面从已核验的开发回执重新执行选择并冻结，然后输出和独立复核两个正式回放。逐点预测写入工作输出目录。

~~~sh
export PYTHONPATH=..
work_dir="$(mktemp -d)"
cp registration_exploratory.md "$work_dir/registration.md"
(cd "$work_dir" && shasum -a 256 registration.md > registration.sha256)

python3 goal_4h_exploratory.py --mode freeze --registration "$work_dir/registration.md" \
  --development receipts/development.json --output "$work_dir"

for mode in replay audit; do
  python3 goal_4h_exploratory.py --mode "$mode" --registration "$work_dir/registration.md" \
    --development receipts/development.json --output "$work_dir" \
    --delivery "$DELIVERY" --meter "$STANFORD_METER" --validation "$VALIDATION_CSV"
done
~~~

需要重建严格开发回执时，使用同一早期验证预测和原始电表执行以下命令。

~~~sh
strict_dir="$(mktemp -d)"
cp registration_strict.md "$strict_dir/registration.md"
(cd "$strict_dir" && shasum -a 256 registration.md > registration.sha256)
python3 causal_4h_residual.py --mode development --registration "$strict_dir/registration.md" \
  --validation "$VALIDATION_CSV" --delivery "$DELIVERY" \
  --meter "$STANFORD_METER" --output "$strict_dir"
~~~
