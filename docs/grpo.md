# 用本地文本模型训练 GRPO

[训练入口](../src/Aevolve/training/grpo.py) 接收一个可求梯度的因果语言模型、一组题、分词器和评分函数。每一步都让当前策略为每个问题独立抽取一组回答，在这组回答内部比较得分，再用回答部分的 token 更新策略。轨迹里保留完整作答，可供下一轮反馈分析使用。

训练需要 PyTorch。用 Hugging Face 权重启动还需要 Transformers 和对应模型的分词器依赖。模型由调用者加载，下面的示例只读取本地模型目录。

## 最小训练

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

from Aevolve.training.grpo import GRPOConfig, fit

start = "models/starting-policy"
tokenizer = AutoTokenizer.from_pretrained(start, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(start, local_files_only=True)
rows = [
    {"question_id": "sum-a", "prompt": "Give only the result of 9 + 6.\nAnswer:", "answer": "15"},
    {"question_id": "sum-b", "prompt": "Give only the result of 7 + 5.\nAnswer:", "answer": "12"},
]

def reward(row, response):
    return float(response.strip() == row["answer"])

config = GRPOConfig(
    steps=2,
    batch_size=1,
    group_size=4,
    max_new_tokens=8,
    top_p=1.0,
    learning_rate=1e-5,
    seed=37,
    device="cpu",
)
result = fit(model, tokenizer, rows, reward, "artifacts/grpo-demo", config=config)
print(result["checkpoint"], result["trajectory_path"])
```

示例按字符串完全相等给分。实际任务建议传入与课程匹配的评分函数。每条记录提供 `question_id` 和 `prompt`，可以另含标准答案、测试或任务元数据。评分函数接收原始记录和仅含模型续写的字符串，返回有限实数。准备题面时先按学生模型要求渲染好角色、对话模板和解答起点。内核调用 `encode(..., add_special_tokens=False)`，超过 `max_prompt_tokens` 的输入会报错，避免截掉题目条件。

训练中的每题 K 次采样都有可能全部成功或全部失败。一次小样例只能检验整条链路。在同组奖励相等时，这一组的策略优势全部为零，单步奖励变化和模型进步是不同的读数。

## 更新规则和预算

- 每轮按 `seed + epoch_index` 洗牌，每个槽位每轮使用一次，尾批保留剩余题目。`batch_size` 按题数计，`group_size` 按每题回答数计。每轮批次数为 `ceil(len(rows) / batch_size)`。
- 每个回答的优势为 `(reward - group_mean) / (sample_std + 1e-6)`。同一题的不同作答只在这一组内相互比较。
- 每次前向仅计回答 token。第一个生成的 EOS 参与优化，提示和尾部补齐不计入。即使 EOS 和 PAD 共用 ID，也按有效长度区分。先对每条回答按有效 token 求均值，再对回答取等权平均。
- 采样用 `temperature` 和 `top_p`。策略比率使用采样时保存的旧策略对数概率与当前对数概率，两者都基于温度缩放后的完整词表。核采样只在抽取 token 时截断。设置 `top_p=1` 可让抽样分布与打分分布相同。
- 比率主裁剪范围默认 0.8–1.2。负优势另有 3 倍保护上限。令 `d = log p_ref - log p_actor`，参考损失使用 `exp(d) - 1 - d`，对数差限制在 ±20，单 token KL 项上限为 10。
- 每批 `update_epochs` 次更新共用这一步的在线样本和固定旧策略概率。`micro_batch_size` 按回答数切分反传，梯度按完整批次的回答数累积。每次应用梯度前按全局范数裁剪。默认使用无权重衰减的 AdamW。训练时模型置于 eval 模式，保留梯度并关闭 dropout，结束后恢复调用前的训练模式。
- 默认 `kl_coef=0.001`。传入 `reference_model=` 可固定另一个同词表的参考模型，留空时复制起始策略。`kl_coef=0` 关闭参考前向与复制。传入 `optimizer=` 可选用已有优化器，应先把模型放到目标设备，再用它的全部可训练参数构造优化器。

## 输出与恢复

`fit` 返回可写入 JSON 的 `steps`、`updates`、`responses`、`mean_reward`、`trajectory_path` 和 `checkpoint`。其中 `steps` 是新采样的批次数，`updates` 是累计优化器更新数，`responses` 和 `mean_reward` 覆盖从起点至当前的所有回答。

每个完整批次训练成功后写入两个 UTF-8 文件。

| 文件 | 每行的内容 |
|---|---|
| `trajectories.jsonl` | 一条回答，含 `epoch`、`step`、`row_index`、`question_id`、`prompt`、`sample_index`、`response`、`reward`、`advantage`、`response_tokens`、`finish_reason` |
| `metrics.jsonl` | 一批汇总，含 `epoch`、`step`、`updates`、`responses`、`mean_reward`、`mean_response_tokens`、`loss`、`kl`、`clip_fraction`、`grad_norm` |

`epoch` 和 `step` 从 1 开始，`row_index` 和组内 `sample_index` 从 0 开始。同一轮的两侧按题号关联，跨批次时使用相同的 `epoch`。在一个批次内，`(step, row_index)` 标识一个完整采样组。停止原因取 `eos` 或 `length`。解码后的 `response` 去掉了特殊符号，`response_tokens` 包括实际抽到的 EOS。多次复用同一批次时，更新诊断值取最后一次更新。

每次运行保存最终检查点，`save_every` 为正时也按指定批次间隔保存。检查点目录使用 `checkpoint-000001` 形式。Hugging Face 模型以 `save_pretrained` 格式写入，普通 PyTorch 模型使用 `policy.pt`。同目录的 `training_state.pt` 保存优化器、固定参考权重、采样器状态、进度和有序训练集指纹。磁盘预算应计入优化器与参考快照。恢复只使用可信的本地检查点。

```python
from dataclasses import replace

# 接续上面的两步例子，再训练一批
resumed = AutoModelForCausalLM.from_pretrained(start, local_files_only=True)
continued = fit(
    resumed, tokenizer, rows, reward, "artifacts/grpo-demo",
    config=replace(config, steps=3),
    resume_from=result["checkpoint"],
)
```

恢复时使用原输出目录、相同模型结构和分词器。内核重载检查点中的策略、固定参考、优化器和抽样状态。`steps` 表示训练应达到的总批次数。允许更改总批次数和保存间隔，其余配置和整份 JSON 记录都要保持一致。重新排序、修改答案或测试用例会触发拒绝。评分函数和分词器的实现由调用方保持一致。日志长度若超过检查点记录的已提交位置，恢复会停止，以免重复写入或丢失中断现场。

## 与历史四卡实验的关系

原 Coding 研究采用 veRL、FSDP 和异步 vLLM，固定 FF E14 起始演员与独立 KL 参考。每轮为 200 题、50 题一批、K8，15 轮合计 60 次更新和 24,000 份作答，每 20 步保存一次。其训练采用 5e-7 学习率、0.7 温度、0.95 top-p、1,024 个回答 token 上限、0.2 裁剪比例及 0.001 KL 系数。下列配置对应这些主要预算。

```python
coding = GRPOConfig(
    steps=60, batch_size=50, group_size=8,
    max_prompt_tokens=1024, max_new_tokens=1024,
    temperature=0.7, top_p=0.95, learning_rate=5e-7,
    clip_ratio=0.2, kl_coef=0.001, max_grad_norm=1.0,
    update_epochs=1, micro_batch_size=1, save_every=20,
    seed=37, device="cuda:0",
)
```

当前参考实现运行于一台设备，直接用 PyTorch 做自回归抽样，逐题生成，前向重算完整前缀。默认 CPU 冒烟把生成上限缩到 128 个 token。完整尺寸的模型还需同时容纳策略、固定参考、梯度和优化器状态。历史多卡的序列调度、每个 rank 的采样流、精度补丁、检查点布局和恢复流程各有专用实现。相同预算可对齐题目曝光与作答量，两个执行器的采样序列和权重更新会有差异。

## 离线验证

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 \
  python -m unittest discover -s tests -p 'test_grpo*.py' -v
```

测试以微型 PyTorch 因果语言模型进行在线采样和真实更新，检查按组归一化、EOS 掩码、裁剪、KL、异常奖励、恢复一致性及换题拒绝。安装 Transformers 时，还会从本地配置随机初始化一个微型 GPT-2，保存模型并直接重新加载。训练依赖缺失时仍可单独核对配置和组内优势。
