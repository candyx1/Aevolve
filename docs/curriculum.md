# 从训练候选到独立外测

以 Coding 为例。安装 `python -m pip install -e '.[curriculum,train]'`，将 `MODEL` 指向本地 Hugging Face 因果语言模型和分词器目录。以下命令使用单张可见的 CUDA 设备。若已有自己的推理服务，可用下文的 JSONL 接口跳过本地采样。CPU 演示直接运行 `aevolve demo`。

## 1. 构题与校准

```bash
MODEL=/path/to/local-model
RUN=runtime/code-run
aevolve generate --domain coding --out "$RUN/bank"
aevolve sample --model "$MODEL" --bank "$RUN/bank/train.json" --device cuda \
  --seed 10 --k 8 --out "$RUN/calibration.jsonl"
aevolve score --bank "$RUN/bank/train.json" --answers "$RUN/calibration.jsonl" \
  --purpose calibration --k 8 --out "$RUN/scores.json"
```

每个背景包含两对题。High 改变一个条件后，目标决策必须改变。Low 的两个条件对应同一决策。例如，有序表查找中，允许查询值恰好等于表中元素时，查找第一个大于与第一个大于等于会发生区别。若所有元素均为偶数而查询均为奇数，两者在合法输入下等价。对于数学题，中间判断相同的两道题仍可能有不同的最终数值。

构题时保留求解器交叉检查、编程见证输入及隐藏用例。历史实验额外按私有归档逐题排重并核对原始锚点。这个可移植版本只依赖生成器及当前题库，使用固定原型隔离，无法保证新用户提供的父模型从未见过相关题目。

## 2. 同一候选池配平

```bash
aevolve select --mode overlap --bank "$RUN/bank/train.json" --scores "$RUN/scores.json" \
  --quotas configs/curriculum/coding_expanded.json --seed 42 --out "$RUN/courses"
```

该配置给 12 个机制按原版和简化版分配 100 个位置。每臂每位置使用一对题，共 200 道。输出的 `plan.json` 保存选择结果、随机种子与校准分数摘要。配对时先寻找难度接近的替换项，再在这个支持集内做条件随机抽取。无法替换的位置允许各臂共享。两侧顺序由题目语义决定。

| 题库 | 选择模式 | 配额文件 |
|---|---|---|
| `--domain math` | `matched` | [math_original.json](../configs/curriculum/math_original.json) |
| `--domain coding --original-only` | `matched` | [coding_original.json](../configs/curriculum/coding_original.json) |
| `--domain coding` | `overlap` 或 `learnable` | [coding_expanded.json](../configs/curriculum/coding_expanded.json) |

可用 `--per-stratum 1` 取代配额文件，在每种原型与版本各选一对。正式训练前请比较各组被替换的位置数和逐侧通过数。[选课原理与接口](selection.md)

## 3. 训练与反馈

```bash
for arm in structure difficulty; do
  aevolve train --model "$MODEL" --course "$RUN/courses/$arm.json" \
    --config configs/curriculum/grpo.json --out "$RUN/$arm"
  aevolve feedback --course "$RUN/courses/$arm.json" \
    --trajectories "$RUN/$arm/trajectories.jsonl" --out "$RUN/feedback-$arm.json"
done
```

[GRPO 示例配置](../configs/curriculum/grpo.json)采用 60 个采样批次，每批 50 题、每题 8 答，共 15 轮。每 20 步保存一次。单设备实现对大模型较慢，初次接入建议先用微型模型和小课表检查显存与长度限制。固定初始参考模型会增加显存占用。可复制配置调整学习率、步数和设备。必须先满足 `max_prompt_tokens`，训练器拒绝悄悄截短题面。

`feedback` 只接受 Coding 的完整训练轮次。奖励来自本题训练用例。统计严格反馈时，再验证负优势程序能否通过对侧的训练及隐藏用例，不将回放分数用于更新。数学中间决策另需专门评估，不能用数值答案替代。[训练与恢复](grpo.md) · [奖励和反馈定义](metrics.md)

## 4. 留出题与多种子

```bash
for arm in structure difficulty; do
  aevolve sample --model "$RUN/$arm/checkpoint-000060" --device cuda \
    --bank "$RUN/bank/heldout.json" --seed 800 --k 8 --out "$RUN/$arm-eval.jsonl"
  aevolve score --bank "$RUN/bank/heldout.json" --answers "$RUN/$arm-eval.jsonl" \
    --purpose evaluation --panel coding-heldout --arm "$arm" --seed 0 --k 8 \
    --out "$RUN/$arm-eval.json"
done
aevolve compare --scores "$RUN/structure-eval.json" "$RUN/difficulty-eval.json" \
  --draws 50000 --out "$RUN/comparison.json"
```

`sample --seed` 控制解码。评测命令的 `score --seed` 填入模型的训练种子。成对实验保持课表、解码流和预算一致。新增训练种子时更换训练配置中的 `seed` 并使用新的输出目录。将同一比较的所有外测分数文件交给一次 `compare`，每个考场都须含有两个方法全部种子的相同题目。每题取单次通过率，再在题目、考场和种子上等权平均。区间条件于这几份权重，只反映题目差异。

## 自有推理与判分接口

```bash
aevolve prompts --bank "$RUN/bank/train.json" --out "$RUN/public-prompts.jsonl"
```

仅将导出的 `question_id` 和 `prompt` 交给推理端。返回 UTF-8 JSONL，每道题的 `sample_index` 从 0 到 K−1 各出现一次。校准必须给出真实分词器的提示长度。同一道题的各次生成使用相同长度。

```json
{"question_id":"q1","sample_index":0,"prompt_tokens":42,"response":"The result is \\boxed{6}."}
```

独立外测题库使用 JSON 数组。数学题至少含 `question_id`、`domain`、`prompt`、`split` 和 `answer`。标准输入输出题将答案改为 `tests` 和可选 `hidden_tests`，每条含字符串 `input` 和 `output`。以下是一道函数调用题的完整示例。请勿向推理端展示测试或参考答案。

```json
[{"question_id":"add-1","domain":"coding","split":"heldout","kind":"callable",
  "prompt":"Implement add(x, y), returning the sum of the integers.",
  "function":"add","positional_arguments":["x","y"],
  "tests":[{"args":[1,2],"result":3}],"hidden_tests":[{"args":[7,-3],"result":4}]}]
```

自定义训练题对还需提供 `source`、`source_id`、`version`、`block`、`pair_id`、`side`、`level`、`decision` 并设置 `split="train"`。左右侧使用相同的配对标识，分别标记 0 和 1。训练同一原型的所有题都应留在同一拆分内。参考[题对校验](../src/Aevolve/curriculum/pool.py)及[程序评分边界](programs.md)。
