# 架构与代码分工

## 三域课程

| 组件 | 输入与职责 | 产物 |
|---|---|---|
| `curriculum/generators` | 使用求解器核对 MATH 和 Coding 的两种条件，并按题族隔离数据 | 含判分依据的候选题与留出题 |
| `curriculum/scoring.py` | 渲染题面、检查完整采样网格、区分训练与隐藏测试 | 逐题通过数、训练奖励与反侧程序回放 |
| `curriculum/pool.py` 和 `selection.py` | 验证题目身份和已有校准，按统一位置分配题对 | 可直接训练的各臂课程与位置清单 |
| `training/grpo.py` | 接收模型、分词器、题目和奖励函数，完成在线采样和优化 | 逐答轨迹、更新指标、检查点 |
| `evaluation/programs*.py` | 在独立进程运行 Python，用父进程中的预期答案判分 | 首个失败原因与完整题正确标记 |
| `curriculum/metrics.py` | 汇总各题、训练种子及考场内的配对差异 | 单种子与等权均值、题目重抽区间 |
| `babyai` | 原生关卡、参考路线、课程、视觉策略、无提示闭环评测 | 训练样本、动作记录与双侧通关统计 |

题目记录中包含标签。模型只接收 `render(row)` 的输出。在线奖励只使用训练用例。留出评测和事后反侧回放可以读取隐藏用例。选课器只接收题对元数据、逐侧通过数和题面长度，不接收模型输出或留出成绩。训练器通过回调取得标量奖励，不反向导入选课和判分模块。

扩展新题族时，先让生成器产出同一背景下的 High、Low 各两侧，再用 `pairs()` 校验。接入已有推理服务时，按[采样契约](docs/curriculum.md)读写 JSONL。可用已有模型替换单设备参考训练器，也可以直接传入判分后的逐题记录调用[比较函数](docs/metrics.md)。

## 数学弱点与 COMMON 协议

实验协议只定义科学流程，数据、模型调用、训练、评测和持久化共用组件。新增同类实验优先增加配置，不复制逐实验 launcher 或历史版本包。

```text
实验配置 + 部署配置
   └─ protocols/weakness/loop
       ├─ BASE/E5 固定网格评测 → 叶子弱点 → 内部池 anchor
       ├─ authoring：冻结任务 → Codex 线程 / mailbox → 新题 / 反馈修订
       ├─ data：V8 demos → 累计引用 → embedding → E5 K16 校准
       ├─ data/rewrite：COMMON 重建 → 证明验证 → 有界修复
       ├─ training：manifest → queue → worker → checkpoint → publication
       └─ evaluation：raw → grade → token replay / wire audit → report / feedback
```

## 模块边界

| 模块 | 职责 |
|---|---|
| `core` | 标准库 I/O、原子写、不可变文件、锁、源码身份。不依赖模型或协议 |
| `authoring/transport.py` | 真实 Codex exec/resume、线程事件与回复绑定。mailbox 是同一请求协议的人工交接方式 |
| `authoring/tasks.py` | anchor / demo 提示、候选版本、反馈、题干照抄检查和题族诊断 |
| `data/selection.py, diversity.py, generation.py` | 复用 V8 的相关技能 demo 采样、不同推理题族优先、仅题干展示和累计引用 |
| `data/embedding.py` | 实际 embedding 请求、身份绑定向量缓存、贪心 cosine 去重 |
| `data/rewrite.py` | COMMON 解答重建、答案一致性、七项证明验证和有界修复 |
| `inference` | 显式 GPU 分配、托管 vLLM、稳定数值 worker、端点路由、请求缓存、仅自身进程清理 |
| `training` | 单套 FullSFT、原生消息/EOS、完整优化器与 RNG 恢复、检查点提交、推理导出、实际数据覆盖审计 |
| `evaluation` | payload、固定采样网格、答案判分、判分输出修复、token 重放、实际 HTTP 审计、同题统计与历史证据读取 |
| `orchestration` | 部署环境和 local/SSH 文件传输 |
| `protocols/weakness` | 固定三层树、弱点与 anchor 选择、闭环状态机。也支持从已验证 COMMON 数据直接训练 |
| `protocols/common` | E1/E4 冻结池实验的选样、分组、训练/评测编排和分析协议 |

`evaluation/payloads.py` 接收明确参数，不导入研究编排器。`training/publication.py` 接收 manifest、step、目录和收据，不知道实验名称。协议层负责路径、epoch 与组别的映射。模型内核不反向依赖协议。

## 身份、恢复和资源

- 启动时冻结配置、输入哈希、模型与源码身份。阶段保存请求、响应、完成收据及产物哈希。修改冻结条件应新建运行目录。源码重构后的旧训练状态和缓存使用原冻结后端恢复。
- Codex 每个技能持久一个线程，同线程加锁，不同线程可并发。保留 `thread.started`、`turn.completed` 等事件、线程 ID 和最终 JSON。完成但尚未提交的回复可恢复。状态不明的调用停止并留证，不盲目重复付费请求。认证继承运行环境，作者子进程不分配本地 GPU。
- 托管服务统一经过 `inference/r6_services.configure_resources`。`AVAILABLE_GPUS` 是明确允许列表，`TARGET_GPUS` / `EDITOR_GPUS` 是子集。TP 不足不能借卡。端点、并发、路由和缓存元数据必须对应实际分配。
- 训练同样遵守 `TRAIN_GPUS` / `TRAIN_GPU`。训练与推理切换前释放自身资源。只结束自己拥有的进程，不处理无关 GPU 作业。
- 当前弱点生成协议显式选择 embedding-only 审核：字段、极明显照抄、embedding 否决。记录题族和 cluster 诊断，不隐式恢复 LLM 语义否决。其他协议原有题族控制继续保留，`strict_family` 是独立配置。embedding 和随机 demo 均不证明数学模板完全不同。
- demo 池须冻结并审核，按目标技能选两个不同题族的题干。所有 demo、anchor、内部池、评测题和累计候选进入去重范围。实际提示、demo IDs、seed、池身份、引用范围及候选父版本均可追溯。

## 评测与完成条件

候选校准固定 K16 seeds 0–15，最终复评固定 K16 seeds 8–23。两者分目录和用途。最终只比较相同 MATH/OMNI 题目、答案、seed 和数值协议，合并权重固定 500:600。历史导出保持历史身份，适配器只核验证据，不将其转换成新请求缓存。

答案等价先用确定性判定，再交给配置的判分模型。仅对截断、格式异常或空证据做有界修复，保留已有有效判分，不重新采样学生答案。COMMON 证明检查使用另一次模型调用，默认可与 teacher 同模型，结果不是形式化认证。

只有生成达标、COMMON 全部通过、训练数据覆盖与全参数审计通过、固定终点模型发布且最终网格完成，才发布 `complete.json`。报告输出总体与全部叶子指标、同题分层 bootstrap 和下一轮反馈。重叠叶子标签、训练随机种子不确定性与同题选弱点造成的开发集偏差必须保留解释边界。

## 维护

`tests/` 覆盖组件和小规模联调，独立于运行时安装包。`scripts/check_repo.py` 检查依赖边界和待发布文件，`scripts/check_wheel.py` 比较 wheel 和当前 Python 源码。旧版及其许可证完整保存在 [legacy](legacy/README.md)，使用独立 Python 环境安装。
