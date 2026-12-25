# 成对课程的迁移与训练反馈

`Aevolve.curriculum.metrics` 接受由字典组成的可迭代对象，返回可直接写入 JSON 的字典。比较函数在调用时加载 NumPy，反馈计数只使用 Python 标准库。下面的示例均为手工构造的小样本，结果只用于说明计算方式。

## 迁移分数与题目配对

```python
from Aevolve.curriculum.metrics import compare

rows = []
for panel, question, trained, reference in [
    ("function", "q1", 3, 1),
    ("stdin", "q2", 1, 2),
    ("stdin", "q3", 0, 1),
]:
    for arm, passed in (("structure", trained), ("difficulty", reference)):
        rows.append(dict(panel=panel, seed=7, arm=arm, question_id=question,
                         passed=passed, total=4))

report = compare(rows, draws=5000, seed=0)
assert report["overall"]["pooled"]["pp"] == 12.5
assert report["overall"]["pooled"]["win_tie_loss"] == [1, 0, 2]
```

每行汇总一个接口、一枚训练种子、一个训练臂和一道题的全部解码尝试。`passed` 是完整通过的次数，`total` 包含失败、截断和无法执行的尝试。两臂默认使用 `structure` 减 `difficulty`，也可按名称指定 `treatment` 和 `baseline`。行内的 `seed` 表示固定训练种子，函数参数 `seed` 控制重抽随机数。

同一接口内，每题先算两臂各自的 `passed / total`。每个训练种子内所有题等权，整体再对各接口等权。合并结果 `pooled` 对输入的训练种子等权。示例中，函数题的提升为 50 个百分点，标准输入题平均下降 25 个百分点，两个接口平均提升 12.5 个百分点。每题的四答估计单次通过概率。把四答中任一通过就记为成功会改变估计目标。

- `panels[panel]` 和 `overall` 都包含 `questions`、`per_seed` 及 `pooled`。按训练种子查找时用字符串键，如 `report["overall"]["per_seed"]["7"]`。每份读数含 `treatment_pct` 和 `baseline_pct` 两个百分数、差值 `pp` 和差值的区间 `question_ci95`，后两者以百分点为单位。
- `win_tie_loss` 依次统计处理臂通过率较高、相等、较低的题数。合并种子时先对同一道题取训练种子平均再判胜平负。跨接口的胜平负直接相加，各题计一次，接口题量会影响这三个计数。估计量 `pp` 仍按接口等权。
- 每次在各接口内部按题有放回抽取原题数，两臂和所有训练种子共用同一批题号索引。每题的 K 次抽样整体保留。逐次计算各接口差再取等权平均，使用经验分布的 2.5% 和 97.5% 分位数。区间只反映固定训练实例下题目的抽样变化。接口和训练种子均未重抽，区间无法估计重训变异。只有一道题的接口在每次重抽中都会重复同一题。
- 程序按接口名、题号、训练种子排序。输入顺序变化不影响同一个随机种子的读数。若题库中存在同题族改写，交给此函数前需先确定独立统计单位。跨接口存在重复任务时，单独按接口抽题也会遗漏相关性。

`panel`、`arm`、`question_id` 使用非空、无首尾空白的字符串。训练种子和重抽种子为非负整数，`draws`、`total` 为正整数，`passed` 为 0 到 `total` 之间的整数。每个接口内的每道题，在所有输入训练种子和两臂下都要恰有一行，且这道题的 `total` 保持相同。不同题允许使用不同的解码次数。重复行、缺失配对、未参与对照的第三臂和非法计数均触发 `ValueError`。题目与种子全集由提交的行确定，调用者需与冻结清单核对整题或整个种子都丢失的情形，并在汇总前核对各臂使用的题面、解码参数和解码种子。

## 训练组内的正负反馈

```python
from Aevolve.curriculum.metrics import feedback

rows = []
for side in (0, 1):
    rows.append({
        "epoch": 1, "pair_id": "boundary", "side": side, "high": True,
        "samples": [
            {"advantage": 1.0, "correct": True, "opposite_correct": False},
            {"advantage": -1.0, "correct": False, "opposite_correct": side == 0},
        ],
    })

counts = feedback(rows)
assert counts["both_mixed_same_epoch"] == 1
assert counts["with_other_full"] == 1
assert counts["both_strict_same_epoch"] == 0
```

每行是一题、一侧、一轮实际用于训练的一组作答。输入应来自同一训练臂和同一训练种子的已接受更新。用逐答实际优势填写 `advantage`，用当时训练测试的判定填写 `correct`。High 在共同合法输入上有不同目标。对相应负优势作答，`opposite_correct` 必须依据对侧完整测试判定，包括事先留出的隐藏用例。共同输入正好输出对侧值的程序还可能在其他测试失败，因此要保留完整验证。若协议先检查共同输入、再跑对侧训练、最后跑对侧隐藏，前一关失败即可记为假。程序超时和运行失败应保留在分母中。缺失的重放证据需在上游补齐，不能用普通整题失败推定已经实现了反向规则。

- `mixed_groups` 计同题同轮中正负优势均出现的组。`both_mixed_same_epoch` 计同一题对同一轮两侧各自都有混合的次数，分母是 `pair_epochs`。两侧可以在一轮中的不同更新步出现。`both_sides_ever_mixed` 允许跨轮，`both_ever_mixed_same_epoch` 则要求至少一轮内共同发生。两者按不同题对计。
- `other_full` 逐份统计 High 中优势为负且反向全过的作答。`with_other_full` 按单侧题轮计严格事件。该组还必须有一份真实正优势、训练正确的作答。同组多条负答满足条件仍只计一次。`strict_rate_high` 与 `strict_rate_mixed` 分别除以全部 High 题轮和其中的混合 High 题轮。`both_strict_same_epoch` 要求同题对两侧在同一轮各自满足严格条件。
- Low 仍计入混合反馈。由于两侧目标一致，方向性错误无定义，Low 从严格指标分母排除。输出 `direction_defined` 标明方向是否有定义，空分母的比率为 JSON `null`。所有反馈比率采用 0 到 1 的比例。`by_epoch` 以轮次字符串为键，`by_level` 以 `high` 和 `low` 为键。

`epoch` 从 1 起，`pair_id` 是非空且无首尾空白的字符串。`side` 为整数 0 或 1，同一题对的 `high` 布尔值必须跨侧、跨轮一致。每个已出现的题对轮次必须有两侧各一行。所有组的 `samples` 必须是相同长度的非空列表。示例使用 K2，实际 K8 协议应额外核对返回的 `group_size == 8` 和预定题对轮次数。每个样本的两个通过标记均需为布尔型。优势为有限数值，正优势须对应本侧答对，负优势须对应本侧答错，非零优势组要求两种符号齐全。全零优势组保留在总分母中。`all_zero_groups` 只计训练全错，`zero_advantage` 逐份统计零优势，也覆盖训练全对的组。

该函数以已签发的逐答标签为输入。在上游核对训练尝试、题对定义、真实测试套件、分组与掩码后再聚合。题内严格反馈记录了可观察的执行证据，推断干预带来的迁移仍需独立完整任务评测。
