# Aevolve

Aevolve builds practice tasks from the mistakes small models make in math, code generation, and embodied navigation. It separates **what the model needs to learn** from **how hard the exercise is**.

A failed attempt identifies a decision worth practicing. Aevolve simplifies the surrounding work, then samples several answers to calibrate difficulty. Paired exercises vary one condition to test whether the decision should change. For example, changing `x > 0` to `x >= 0` changes how many roots of `x(x − 1) = 0` are valid.

Math and coding runs use group relative policy optimization (GRPO) with final-answer checks or executable tests. BabyAI uses visual observations, action replay, and full-episode success.

## Selected results

| Model | Evaluation | Result |
| --- | --- | --- |
| Qwen2.5-Math-1.5B | 582 held-out problems, three curriculum rounds | Accuracy rose from **31.92% to 41.67%**. The same checkpoint scored 72.88% on a separate 1,500-problem MATH development set. |
| Qwen2.5-Coder-1.5B | 108 held-out AtCoder problems, eight samples per problem | Estimated pass@1 rose from **31.83% to 36.69%** in one training run with pairs that kept the same decision. |
| Qwen2.5-VL-3B | Five native BabyAI tasks, 96,000 actions per training seed, three seeds | **95.97%** success with targeted practice versus **69.43%** with difficulty-based selection. |

- **Difficulty calibration.** Before training, the models solved 2.16% of hard math problems and 2.61% of hard coding problems. On an independent retest of the derived exercises, they solved **50.56%** and **47.97%**, respectively.
- **Coding feedback.** Both courses had 49.75% calibration accuracy. Prioritizing a specific failure raised the share of eight-answer groups containing both a correct program and that failure from **9.0% to 14.4%**.
- **BabyAI transfer.** Across eight seeds, paired practice raised success on **both** target placements in unseen layouts from **27.00% to 37.50%** compared with practicing hard episodes.

## Quick start

Use Linux and Python 3.11+. The [multidomain implementation](https://github.com/candyx1/Aevolve/tree/refactor/multidomain-curricula) includes a CPU demo with fixed answers.

```bash
git clone --branch refactor/multidomain-curricula https://github.com/candyx1/Aevolve.git
cd Aevolve
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
aevolve demo
```

The demo checks scoring, calibration, and course selection. The reported experiments used separate training runs. Model weights, private datasets, and rollout logs are excluded.

[Curriculum workflow](https://github.com/candyx1/Aevolve/blob/refactor/multidomain-curricula/docs/curriculum.md) · [GRPO](https://github.com/candyx1/Aevolve/blob/refactor/multidomain-curricula/docs/grpo.md) · [BabyAI](https://github.com/candyx1/Aevolve/blob/refactor/multidomain-curricula/docs/babyai.md) · [Program execution safety](https://github.com/candyx1/Aevolve/blob/refactor/multidomain-curricula/docs/programs.md) · [Earlier R6.2 workflow](https://github.com/candyx1/Aevolve/blob/7681f27b40221a8c32ca8868e250d5d0c20ca868/README.md) · [License](LICENSE)
