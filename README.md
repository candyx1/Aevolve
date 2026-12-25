# Aevolve

**Aevolve turns model failures into targeted practice for math reasoning, code generation, and embodied agents.**

The framework separates the skill a model needs to learn from the difficulty of the task. It analyzes failed solutions, programs, and action sequences to find the decision that matters. It then simplifies the surrounding work and uses repeated attempts to match each exercise to the model’s current ability.

## Results

| Domain | Model | Highlights |
| --- | --- | --- |
| Math | Qwen2.5-Math-1.5B | Three curriculum rounds raised accuracy from **31.92% to 41.67%** on 582 held-out problems. Accuracy reached **72.88%** on the 1,500-problem MATH development set. |
| Code generation | Qwen2.5-Coder-1.5B | Pass@1 rose from **31.83% to 36.69%** on 108 held-out AtCoder problems. |
| Embodied agents | Qwen2.5-VL-3B | Direct transfer to five BALROG BabyAI tasks peaked at **61.60%** success. Training in the native environment reached **95.97%** across three seeds, **26.53 percentage points** above the difficulty-based baseline. |

## How Aevolve learns from failures

- **Calibrate difficulty.** The models solved just 2.16% of the original math problems and 2.61% of the coding problems. On fresh attempts at the derived exercises, success reached **50.56%** and **47.97%**, respectively.
- **Target specific mistakes.** Aevolve verifies answers and runs generated programs to guide GRPO training. At matched starting accuracy, targeted selection raised the share of groups containing both a correct program and the specified error from **9.0% to 14.4%**, a **60% relative gain**.
- **Practice decisions in pairs.** Changing one condition can change the right action. In BabyAI, paired training raised the share of unseen layouts solved under both target placements from **27.00% to 37.50%**.
- **Replay trajectories.** Action replay revealed where agents stalled after finding the right object. Reallocating **1.79%** of action labels raised PutNext success from **56.25% to 73.24%** at the same training budget.

## Quick start

Run the CPU demo on Linux with Python 3.11+ to try scoring, calibration, and course selection.

```bash
git clone --branch refactor/multidomain-curricula https://github.com/candyx1/Aevolve.git
cd Aevolve
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
aevolve demo
```

[Build a curriculum](https://github.com/candyx1/Aevolve/blob/refactor/multidomain-curricula/docs/curriculum.md) · [Train with GRPO](https://github.com/candyx1/Aevolve/blob/refactor/multidomain-curricula/docs/grpo.md) · [Run BabyAI](https://github.com/candyx1/Aevolve/blob/refactor/multidomain-curricula/docs/babyai.md) · [Program execution](https://github.com/candyx1/Aevolve/blob/refactor/multidomain-curricula/docs/programs.md) · [Legacy setup](https://github.com/candyx1/Aevolve/blob/7681f27b40221a8c32ca8868e250d5d0c20ca868/README.md) · [License](LICENSE)
