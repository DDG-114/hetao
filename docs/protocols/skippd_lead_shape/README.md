# Stanford 第 4 小时几何形状校准

校准保留每次起报第 13–16 步的平均功率，将四个 15 分钟点的形状向固定屋顶太阳几何曲线调整。四步均在白天且预报和几何均值达到登记下限时才调整，每步的变化上限为 1.0 kW。第 1–12 步保持原输出。计算使用当次起报的原预测和确定的太阳几何。[固定登记](registration.md) · [校准代码](lead_shape_4h.py)

## 冻结及正式复算

用当地 8 月 8–23 日验证段的 778 次完整白天起报拟合。在 8 月 24 日起报至 9 月 13 日 13:00 结束的验证段中，按两个验证月段均达 95% 且较弱月改善的规则，冻结全样本几何混合、权重 1.0。最弱验证月提升 0.04089 个百分点，8 月尾段为 96.03909%、9 月前段为 95.58510%。冻结后按原计分窗口和原始分钟电表进行正式回放。[开发回执](receipts/development.json) · [冻结回执](receipts/frozen.json)

| 容量 | 9 月第 4 小时 | 10 月第 4 小时 | 两月等权 |
| --- | ---: | ---: | ---: |
| 30.0 kW | 95.00607% → **95.06056%** | 96.06475% → **96.13424%** | 95.53541% → **95.59740%** |
| 30.1 kW-DC | 95.02266% → **95.07697%** | 96.07783% → **96.14708%** | 95.55024% → **95.61202%** |

独立脚本从 431,041 个原始分钟值重建每个完整季度，逐行核对 167,952 条预测的起报、目标、评分标记和实测缺测位置。10,497 次起报的第 13–16 步平均功率最大差为 3.55 × 10⁻¹⁵ kW。30.0 kW 下，9 月和 10 月分别有 6,650 和 10,128 个评分点，11、12 月均无实测评分点。[独立逐点核验](receipts/raw_pair_audit.json) · [Stanford 原始分钟资料](https://purl.stanford.edu/jj716hx9049) · [30.1 kW-DC 论文口径](https://arxiv.org/pdf/2207.00913#page=5)

按 30.0 kW 口径，在各月内以目标当地日期连续三天成对抽样，重复 20,000 次。9 月提分的经验 95% 区间为 **0.01336–0.11009 个百分点**，10 月为 **0.04476–0.11304 个百分点**，两个模型各自最弱月的差值为 **0.01472–0.11005 个百分点**。抽样保留每个日期的实际评分点数，区间反映已观测日期的敏感性。[配对日期区块回执](receipts/raw_pair_audit.json)

## 复现

在本目录运行，使用 Python 3.10 或更新版本。准备含原始预测和证据校验清单的封存交付目录、原始 Stanford 分钟电表、以及第 4 小时的验证逐点文件和同目录的冻结模型清单。验证档案摘要见 [历史验证回执](../skippd_stress_audit/validation_4h_receipt.json)。生成器会先冻结选择再打开正式回放文件。独立脚本单独从原始分钟电表建真值并对照基线和候选。预测生成后的 gzip 文件头可随生成时间变化，独立脚本核对解压后的完整 CSV 摘要。

~~~sh
export PYTHONPATH=../skippd_stress_audit:../skippd_stress_audit/exploratory_4h
export PYTHONDONTWRITEBYTECODE=1
out="$(mktemp -d)"
cp registration.md "$out/registration.md"
(cd "$out" && shasum -a 256 registration.md > registration.sha256)

for mode in development formal; do
  python3 lead_shape_4h.py --mode "$mode" --registration "$out/registration.md" \
    --validation "$VALIDATION_CSV" --meter "$STANFORD_METER" \
    --delivery "$DELIVERY" --output "$out"
done

python3 verify_lead_shape.py --meter "$STANFORD_METER" \
  --baseline "$DELIVERY/evidence/regional/skippd_2019/4h/test_predictions.csv.gz" \
  --alternative "$out/formal_predictions.csv.gz" --output "$out/raw_pair_audit.json"
~~~
