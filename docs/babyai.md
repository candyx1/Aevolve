# BabyAI 的课程干预与位置交换评测

这里要检验的是，学生在原布局上失败之后，怎样安排后续练习才能提高**从完整起点独立通关**的概率。重点练习可以用普通路线状态，也可以让学生比较两段动作相同、下一步正确动作不同的经历。最终测验把目标和一个诱饵交换位置，要求学生在原侧和交换侧都独立行动到终局。

## 本地 CPU 验证

在仓库根目录执行。基础验证使用上游 MiniGrid 的原生 BabyAI 指令验证器、局部 RGB 渲染和动作系统。它不下载模型，也不需要研究数据快照。

```bash
python -m pip install -e '.[babyai]'
python -m Aevolve.babyai smoke
python -m unittest discover -s tests -p 'test_babyai*.py' -v
```

如需验证实际的参数更新，另装 PyTorch 后执行下列命令。CPU 线程数可以根据机器调整。

```bash
python -m pip install 'torch>=2.2'
OMP_NUM_THREADS=1 python -m Aevolve.babyai smoke --fit
```

`smoke` 从每种任务生成 4 个训练布局。它用显式的全失败示例检查三组课程可否按相同预算编排，并用均匀随机策略完整执行 4 对测试起点，逐步重放所有动作。`--fit` 改用小型图文网络，按 Finish 课程训练 5 个更新，再执行同样的双侧验证。这里的训练失败标记是接口测试夹具。实际实验应从同一个父模型取得每个训练布局的原生终局反馈。

## 原生环境与控制变量

代码使用 MiniGrid 公开的 `RoomGridLevel`、BabyAI 指令和验证器，重新实现任务生成及课程干预。参考测试使用 MiniGrid 3.3.0 与 Gymnasium 1.4.0。生成器保留研究的五种任务、房间大小、六个动作和原始步限。历史实验使用另行固定的模拟器分支，布局与检查点需要在当前环境重新生成及核验。发布包中的种子只用于当前生成器，无法据此还原历史面板的逐格内容。

| 任务键 | 要完成的操作 | 交换目标 | 原生步限 |
|---|---|---|---:|
| `goto` | 面向指定物体 | 普通复习与无交换对照 | 64 |
| `pickup` | 拿到指定物体 | 待拿物 | 64 |
| `open` | 打开连接两个房间的锁门 | 唯一匹配门色的钥匙 | 128 |
| `putnext` | 将指定物体放到固定物旁 | 待搬物 | 128 |
| `pick_up_seq_go_to` | 先拿起第一件物体，再走到第二件物体前 | 第一件物体 | 128 |

`clean` 是生成时的净空对照。向起始房间的两个不同空格插入同类异色和同色异类诱饵，得到 `original`。交换目标与所选诱饵的位置得到 `swapped`。Open 只移动钥匙和诱饵，锁门原地保留。每次修改都会重新绑定原生验证器、检查角色唯一性、指令、位姿和物品位置。交换必须恰好对调两格。PutNext 已经相邻、持有物歧义、超出步限或原生回放无法通关的布局都会淘汰。

`build_panel` 按任务固定种子区间顺序筛选，平衡两种诱饵。要求原双诱饵布局保留净空侧的规范任务路线。交换侧可以有更短或更长的路线。生成器按双诱饵布局的完整网格和“指令＋首帧”排重。传给 `--exclude` 的面板同时保留种子排除。配对内部允许首帧相同，机器人需要主动移动才能看到交换格。发布版只对用户显式提供的排重范围负责，冻结清单含重置指纹，重建不一致时立即报错。

## 从父模型反馈到三种课程

以下是小规模接口示例。运行目录中各个输出文件均采用独占创建。再次运行时请使用新的文件名。CPU 小型网络用于检查训练和评测流程，论文规模的比较需要替换为训练过的父点，并对所有课程臂使用同一个初始权重。

```bash
python -m Aevolve.babyai panel --split train --per-task 4 --base-seed 300 \
  --tasks goto pickup open putnext pick_up_seq_go_to --output train.json
python -m Aevolve.babyai panel --split test --per-task 1 --base-seed 5000 \
  --exclude train.json --output test.json
python -m Aevolve.babyai diagnose --panel train.json --backend tiny \
  --seed 2 --output wins.json
```

`diagnose` 让父模型在每个训练布局的完整原双诱饵起点独立行动一次，只保留原生通关位、父点配置及面板摘要。训练入口核对父点的初始化种子或所加载权重的摘要。选课器核对布局身份和二值反馈，按父模型失败且确实存在合格练习对的布局确定重点练习名单。每个合格失败布局先入选一次，再开始下一轮无放回打乱。示例中的每个更新含 8 条共同复习标签和 4 对重点决策，共 16 条标签。

| 课程 | 共同复习 | 重点练习 |
|---|---|---|
| Hard | 每训练布局两次普通路线复习 | 对每个入选失败布局，抽取两条普通路线决策 |
| Structure | 复用 Hard 的普通复习 | 在同一位姿和导航历史下，原侧应避开诱饵，换位侧应立即拿起目标 |
| Finish | 将少量 PutNext 拿起后的中间状态换成同一布局的最终放置 | 完整保留 Structure 的匹配练习 |

Structure 的两侧由相同的纯导航动作前缀到达同一诱饵位置。原侧与交换侧的任务指令、动作历史、位姿、时钟和空手状态一致，画面及正确首动作集合提供区分。用离线几何搜索得到所有并列的最短任务相关首动作。可移动物仅允许任务相关的拿取、放置或开锁交互。每个选中前缀都可以在原生环境重置重建。两侧标出的每个合格首动作，都须有一条在剩余步数内成功的原生见证路线。生成候选池时可以用 `--heldout` 排查测试初始视图和栅格的交叉复用。教师取标签只接受训练身份。

Finish 对齐 Hard 的 PutNext 正确放置标签数量。只在本轮普通复习还未覆盖最终放置的布局上修改，每布局最多一条。替换前后均为双帧。新课程保持 Structure 的全部重点配对、每个布局的出现次数、标签数、图像数和更新次数。中间动作的监督随替换减少，单凭这一对照无法区分补足放置与减少中间复习的贡献。若没有合格失败布局，或者可替换位置不足，生成器明确报错。若配额差为零，Finish 与 Structure 相同，可从 `replacements` 查到。

```bash
for arm in hard structure finish
do
  python -m Aevolve.babyai course --panel train.json --wins wins.json --heldout test.json \
    --arm "$arm" --pairs-per-step 4 --seed 2 --output "$arm-course.json"
  OMP_NUM_THREADS=1 python -m Aevolve.babyai train --panel train.json --wins wins.json \
    --heldout test.json --arm "$arm" --pairs-per-step 4 --seed 2 --backend tiny \
    --output "$arm.pt"
done
```

每个决策含完整重置身份、供训练使用的动作前缀、最后至多两幅图像的摘要，以及可接受的首动作集合。训练时重新渲染并核对摘要。课程让每个训练布局在共同复习中出现两次，重点部分共安排与训练布局数量相同的练习对。原规模的五任务各 64 个训练布局对应 320 局，每步 8 对重点决策、16 条共同复习，40 次更新，合计 1,280 条决策监督。这个预算设计需要总布局数能被 `--pairs-per-step` 整除。

## 策略与训练目标

学生只看到原生任务文本、最近最多八个动作和最近一至两幅局部图像。原始 RGB 来自 7×7 局部视野，以 16 像素瓦片渲染为 112×112，再以最近邻放大到 280×280。动作顺序固定为 `left, right, forward, pickup, drop, toggle`。若多个最短首动作均合格，目标是这些正确动作的概率总和。每批对各样本的负对数概率质量求平均，乘 0.16 后反向传播，按实际样本数合并微批，裁剪梯度范数至 1，使用 AdamW 更新。

`tiny` 使用小型卷积视觉编码器、按顺序排列的指令词嵌入和动作历史嵌入。生产规模路径 `qwen` 读取用户提供的本地 Qwen2.5-VL Safetensors 模型、处理器和分词器。它冻结基础参数，对语言层自注意力的 q、k、v、o 投影各加秩 16、缩放系数 2 的低秩残差。下一步直接从六个单 token 对应的分数中选动作。保存的增量会绑定基础模型文件、配置和分词器摘要。原生资料、固定模型及历史运行产物由使用者自行准备。

```bash
python -m pip install -e '.[babyai,train]'
python -m Aevolve.babyai diagnose --panel train.json --backend qwen --model ./base-vl \
  --weights ./parent.pt --seed 2 --output vl-wins.json
python -m Aevolve.babyai train --panel train.json --wins vl-wins.json --heldout test.json \
  --backend qwen --model ./base-vl --weights ./parent.pt --arm structure \
  --pairs-per-step 4 --seed 2 --lr 0.00005 --microbatch 2 --output structure-vl.pt
```

上例中的 `parent.pt` 采用本模块 `TorchPolicy.save` 格式。也可省去对应的两个 `--weights` 参数，直接从用户提供的基础模型开始。大模型所需内存取决于其规模及微批大小。默认设备为 CPU。若使用已有的授权计算设备，可显式指定 `--device`。自定义策略只需实现 `logits(observations)` 并为每条观测返回六个有限分数。

## 双侧完整评测与配对统计

```bash
python -m Aevolve.babyai evaluate --panel test.json --backend tiny \
  --weights finish.pt --seed 11 --condition pair --output finish-eval.json
```

双侧评测覆盖四类拿取相关任务。每侧从时钟零、空手、无动作前缀和单帧开始。模型自行选择全部动作，原生验证器给出终止和奖励。每个布局和抽样序号都使用独立的条件随机流；跨方法及参与同一配对统计的训练种子使用同一评测种子。执行后逐局重新跑完整动作序列，验证原生结果。单独检查含 GoTo 的五任务时，使用 `--condition original` 或 `--condition clean`。

`task_macro.both` 表示同一布局的两侧均成功，先在每种任务内平均，再按任务等权。报告还提供单侧成功、两侧均失败，以及描述性的任务内两侧边际成功率乘积。布局共同难度也可能带来配对依赖。以下 Python 接口可跨多个模型种子比较两个课程臂。输入字典的键是训练种子，值是 `evaluate_pairs` 返回的第二个对象。

```python
from Aevolve.babyai import compare_arms, evaluate_pairs, load_panel

layouts = load_panel("test.json")

def assess(agents):
    return {
        seed: evaluate_pairs(agent, layouts, namespace="paired-holdout")[1]
        for seed, agent in agents.items()
    }

def contrast(structure_agents, hard_agents):
    return compare_arms(assess(structure_agents), assess(hard_agents), seed=7)
```

比较器要求两个方法具有一致的训练种子、布局、抽样序号和同侧随机流。先合并同一布局的重复抽样，再给出训练种子的双侧精确符号翻转检验，以及按训练种子与任务内布局交叉重抽的 95% 区间。多次动作采样无法扩大独立训练种子数量。位置交换可能改变导航距离和任务难度，同一对的首幅图像也可能完全相同。比较结果应结合任务和路线差异解释。
