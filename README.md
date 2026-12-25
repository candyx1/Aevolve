# Aevolve

Aevolve 研究如何根据学生当前的能力选择练习。它将同一背景下的两道题配成一对，分别控制每侧难度，并比较关键条件改变后是否必须切换决策。MATH 和 Coding 使用完整答案或程序判分，BabyAI 使用原生环境中的整局通关。

## 快速开始

使用 Linux 和 Python 3.11 以上版本。在本仓库根目录创建独立环境。如果机器已经配置过旧版 Aevolve，先清除指向旧工作区的导入路径。

```bash
unset PYTHONPATH
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
aevolve demo
```

示例使用已知答案和空答检查两个条件下的判分、校准和选课。输出是三张小课表，不需要下载模型、连接服务或占用 GPU。

| 任务 | 入口 | 说明 |
|---|---|---|
| 生成 MATH、Coding 题对，逐题校准、选课和评测 | `aevolve --help` | [完整流程](docs/curriculum.md) · [选课算法](docs/selection.md) |
| 训练文本模型 | `aevolve train --help` | [单设备 GRPO 与续训](docs/grpo.md) |
| 判定完整程序和反侧反馈 | `aevolve score`、`aevolve feedback` | [标准输入输出与函数调用](docs/programs.md) |
| 比较多训练种子与多个考场 | `aevolve compare` | [统计口径](docs/metrics.md) |
| BabyAI 关卡、视觉策略与配对通关 | `python -m Aevolve.babyai smoke` | [具身任务](docs/babyai.md) |
| 数学技能诊断、生成修订和 Full-SFT | `aevolve-loop`、`aevolve-weakness`、`aevolve-study` | [弱点闭环](docs/weakness.md) |

## 按需安装

```bash
# 文本课程的配平求解器、数学判分与统计
python -m pip install -e '.[curriculum]'
aevolve generate --domain math --out runtime/math
aevolve generate --domain coding --out runtime/coding

# 原生具身环境和不依赖权重的检查
python -m pip install -e '.[babyai]'
python -m Aevolve.babyai smoke

# 本地模型推理和优化，按硬件选择合适的 PyTorch 构建
python -m pip install -e '.[train,curriculum,babyai]'
python -m Aevolve.babyai smoke --fit
```

Coding 的内置执行器需要 Linux 的 `memfd_create` 和系统库 `libseccomp.so.2`。隔离不可用时停止评分。共享内核的本地隔离能力有限，处理外部提交前请阅读[执行边界](docs/programs.md)。

## 数据与实现范围

- 生成器包含自建与公开题机制改编的模板。默认生成 480 道 MATH 训练候选和 960 道 Coding 训练候选，各另有 160 道按原型留出的题。公开题原文、原始题库、原始轨迹、权重及个人配置均未随包分发。
- 本仓库提供便携训练和评测实现。文本 GRPO 采用单设备 PyTorch，具身任务使用上游 MiniGrid。历史多机调度、集群路径、实验缓存及私有模型未移入运行库。小样例验证代码路径，不能据此推断论文成绩。
- 早期 R6.2 生成框架和其 OpenEvolve 版本完整保存在 [legacy/](legacy/README.md)。按旧文档运行时以该目录为根，另建独立环境。两代软件都使用 `Aevolve` 作为 Python 导入名。

## 开发检查

```bash
python -m pip install -e '.[checks]'
python -m unittest discover -s tests -v
python scripts/check_repo.py
```

安装 `train` 扩展可启用微型语言模型和视觉策略的 CPU 测试。各组件边界与扩展方式见 [ARCHITECTURE.md](ARCHITECTURE.md)。许可证见 [Apache-2.0](LICENSE) 和 [第三方说明](NOTICE)。
