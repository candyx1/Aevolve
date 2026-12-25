# 数学弱点闭环与 Full-SFT

从固定技能树诊断数学弱点，使用 Codex 生成新题，经 embedding 去重、学生难度校准、COMMON 解答重写、FullSFT 和复评，输出下一轮反馈。实验定义、部署资源和模型内核分别管理，详见 [ARCHITECTURE.md](../ARCHITECTURE.md)。

## 安装

Python 3.11+、Linux。完整执行需要原生 Qwen 数学模型、PyTorch/Transformers/Accelerate 和独立的 vLLM 服务环境。当前稳定推理后端面向 SM120。数据、权重与凭据由运行者提供。

```bash
# 若环境指向历史 Aevolve 包，先清除其导入路径
unset PYTHONPATH
python -m pip install -e '.[execution]'
cp configs/experiments/weakness_loop.json experiment.local.json
cp configs/deployments/weakness.example.json deployment.local.json
```

自动出题需要已登录且可执行的 [Codex CLI](https://developers.openai.com/codex/noninteractive/)。`author.executable` 可填写绝对路径。无需把认证信息写入仓库。不能自动调用时，将 `author.mode` 改为 `mailbox`。

## 准备输入

编辑 `experiment.local.json` 中的数据和 BASE/E5 模型路径。相对路径以 `--workspace` 为根。首次运行使用新的 `run_root`。

| 输入 | 最小字段 |
|---|---|
| `questions`，JSON 数组 | `question_id, cohort, problem, expected_answer`。cohort 为 `math500` / `omni600` |
| `tree`，JSON 对象 | `leaves: [skill_id]`，`nodes[skill_id].path` 为三层路径 |
| `labels` / `pool_labels`，JSON 数组或 JSONL | `question_id, required_leaf_skill_ids: [skill_id]`。为 null 时由 labeler 两次归属取交集 |
| `training_pool`，JSON 数组 | `problem_id, problem`。anchor 只从内部训练池取 |
| `demos`，JSON 数组 | `problem_id, problem, skills, family_id, reviewed: true, review_evidence`。每个目标技能至少两个不同题族的已审核 demo |

不得把评测题放进 demo 池。生成提示只展示 demo 和 anchor 的题干，要求改变条件与目标结构、对象配置和推理依赖。anchor 只作思路及题型参考。

编辑 `deployment.local.json`，`initial_model` 与 `tokenizer_path` 均指向 E5。配置本地 `judge`、`roles.teacher`、`roles.labeler`、`roles.embedding` 的 checkpoint。可另配 `roles.verifier`，默认 teacher 另一次调用验证。示例教师/判分器使用 TP2，embedding 使用 TP1 pooling。

部署必须填写 `AVAILABLE_GPUS`。`TARGET_GPUS`、`EDITOR_GPUS`、`TRAIN_GPUS` 均为其子集，`TRAIN_GPU` 默认允许列表首卡。此弱点 FullSFT 协议要求四张训练卡，首张等于 `TRAIN_GPU`。阶段只释放自身资源，不结束无关进程，不按忙闲状态猜测授权。

创建绑定 E5 身份的训练模板，检查参数后将 `training.template` 指向它，

```bash
aevolve-loop template --model /absolute/path/to/E5 \
  --output data/weakness/reviewed_fullsft_template.json
```

模板采用全参数训练、chunked CE、FSDP。实验配置声明 epoch 和学习率。默认 15 轮、全局 batch 4、初始 LR 1e-6、覆盖完整预算的 cosine、无 warmup、最大长度 8192、拒绝截断。保留完整训练状态和指定 epoch 的推理导出。

## 运行闭环

```bash
# 冻结配置、输入和模型/源码身份。不启动 GPU
aevolve-loop init --config experiment.local.json --deployment deployment.local.json --workspace "$PWD"
# 诊断 → 出题/修订 → embedding → K16 → COMMON → FullSFT → 复评
aevolve-loop run --config experiment.local.json --deployment deployment.local.json --workspace "$PWD"
aevolve-loop status --run-root runtime/weakness_loop
```

同一命令重跑会恢复已完成阶段。冻结输入或源码变化时需使用新目录。默认 MATH1500 + OMNI1500，最终 K16 seeds 8–23，分别报告两部分并按 500:600 合并。也支持 MATH500 + OMNI600。不评测 UTILITY。

默认选择 E5 准确率不超过 30%、支持题数至少 20 的最多七个叶子，可用 `generation.skills` 固定范围。每轮 256 题，Codex 按叶子续接持久线程，每次 16 题、最多四路并发。同一线程串行。审核保留字段/格式、极明显照抄和 cosine ≥ 0.97 否决。题族记录为诊断，默认不做额外语义审核。去重覆盖 demo、anchor、内部池、评测题、当前批和累计候选。

学生 E5 对候选做 K16 seeds 0–15，命中 5–12 次进入 COMMON。其他候选携带反馈修订。达到目标后使用该批全部合格题，可能超过 800。COMMON 固定题干/答案，重建解答并独立调用七项证明检查，失败最多修复五次，不回退旧解答。预算耗尽或验证未通过时不会启动训练。

`mailbox` 模式会返回 `WAITING_AUTHOR` 和请求文件。按请求的 schema 准备回复信封 `{"request_hash":"请求中的哈希","author":"作者标识","value":{"candidates":[...]}}`，提交后重跑 `run`，

```bash
aevolve-loop submit --request /path/to/requests/task.json --response /path/to/reply.json
```

主要产物，`targets.json`、`selected.json`、`verified.json`、`sft/`、`report.json`、`next_round_feedback.json`。后者供下一轮设置目标与初始化模型。当前命令只完成预先声明的一轮训练预算。同题诊断及复评属于开发集比较。

## 复用已有数据和评测

已经有 COMMON 数据时，使用 [5轮](../configs/experiments/weakness_common805_5epochs.json) / [15轮](../configs/experiments/weakness_common805_15epochs.json) 配置和 `aevolve-weakness audit → prepare → run`，跳过出题与重写。`prepare` 还需 `--deployment` 与 `--template`。各子命令的 `--help` 列出参数。

`evaluation.reuse` 可设置 `{"BASE":"完成目录","E5":"完成目录"}`，仅复用相同题目、答案、seed、模型身份及数值协议的完整证据。协议变化会拒绝复用。历史结果仍可用 `aevolve-weakness report --reference E5=目录 --reference TRAINED=目录 ...` 只读比较，不能伪装成新版推理缓存。旧 COMMON E1/E4 冻结题池实验保留 `aevolve-study` 入口。
