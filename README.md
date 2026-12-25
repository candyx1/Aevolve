# Aevolve

**Aevolve turns failed solutions, programs, and action sequences into practice tailored to a model’s current ability.** It builds curricula for mathematical reasoning, code generation, and embodied agents.

A model can fail a problem because it missed a single condition or because it lost track of a long calculation. Aevolve separates those two sources of difficulty. It identifies a decision in the failed attempt, simplifies the work around it, and checks whether the student can learn from the resulting exercise.

[Core implementation](https://github.com/candyx1/Aevolve/tree/refactor/multidomain-curricula/src/Aevolve) · [Results](#results) · [Quick start](#quick-start) · [Build a curriculum](#build-a-curriculum)

## One decision, two exercises

Consider the roots of $x(x-1)=0$. Changing a single inequality determines whether zero is a valid solution.

| Exercise | Valid roots | Sum of roots | Number of roots |
| --- | --- | ---: | ---: |
| Solve with $x > 0$ | 1 | 1 | 1 |
| Solve with $x \geq 0$ | 0, 1 | 1 | 2 |

If the exercise asks for the sum, a student can ignore zero and still earn full credit both times. Asking for the **number of roots** makes the decision visible to the reward function.

The same idea applies to code and navigation. A test case with a value exactly on a search boundary distinguishes `>` from `>=`. Swapping a target and a distractor in BabyAI tests whether an agent follows the instruction when a familiar route leads to the wrong object.

## How the curriculum works

1. **Diagnose a failure.** Inspect a derivation, replay a failing program, or trace an agent’s actions. Identify the condition that should change the next decision.
2. **Generate paired exercises.** Keep the background fixed and vary that condition. Check the expected answers, distinguishing test cases, or acceptable actions on both sides.
3. **Calibrate difficulty.** Sample several attempts from the current student on each side. A mix of successes and failures gives the optimizer examples to compare. Match exercises by topic and observed difficulty when comparing selection strategies.
4. **Train and evaluate.** Use Group Relative Policy Optimization (GRPO) with verified answers or executable tests for text tasks. For BabyAI, train on planner actions and replay complete episodes on unseen layouts.

**Difficulty** selects exercises using the student’s success rates. **Structure** favors matched pairs where the correct decision changes. Comparing the two at the same training budget helps measure what paired practice contributes beyond difficulty selection.

## Results

| Domain | Student | Evaluation | Result |
| --- | --- | --- | --- |
| Math | Qwen2.5-Math-1.5B | 582 held-out problems, three curriculum rounds | **31.92% → 41.67%** accuracy |
| Math | Qwen2.5-Math-1.5B | 1,500-problem MATH development set | **72.88%** accuracy |
| Code generation | Qwen2.5-Coder-1.5B | 108 held-out AtCoder problems | **31.83% → 36.69%** Pass@1 |
| Code generation | Qwen2.5-Coder-1.5B | LiveCodeBench v6, 1,055 problems | **+1.5 percentage points** over training on a sample of X-Coder data at the same budget |
| Embodied agents | Qwen2.5-VL-3B | Direct transfer to five BALROG BabyAI tasks | **61.60%** peak success |
| Embodied agents | Qwen2.5-VL-3B | Native BabyAI training, three seeds | **95.97%** success, **26.53 points** above the difficulty baseline |

### What changed during training?

- **More opportunities to learn.** The students solved 2.16% of the original math problems and 2.61% of the original coding problems. On independent attempts at the derived exercises, success reached **50.56%** and **47.97%**, respectively.
- **More informative program failures.** With starting pass rates matched, the share of groups containing both a correct program and the targeted error rose from **9.0% to 14.4%**. That is a **60% relative increase**.
- **Better transfer across layouts.** Paired training raised the share of unseen BabyAI layouts solved under both target placements from **27.00% to 37.50%**.
- **Better follow-through.** Action replay showed that agents could reach the right object and still fail to place it. Reallocating **1.79%** of action labels to practice those final steps raised PutNext success from **56.25% to 73.24%** with the same amount of supervision.

## Quick start

Use Linux and Python 3.11 or later. The CPU demo runs scoring and course selection on a small set of labeled examples without downloading a model.

```bash
git clone --branch refactor/multidomain-curricula https://github.com/candyx1/Aevolve.git
cd Aevolve
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
aevolve demo
```

Generate a math exercise bank or try a short BabyAI rollout in MiniGrid.

```bash
aevolve generate --domain math --out runtime/math
python -m pip install -e '.[babyai]'
python -m Aevolve.babyai smoke
```

## Build a curriculum

The following example uses a local Hugging Face causal language model, a CUDA device, and Linux with `libseccomp` for program execution. Set `MODEL` to a directory containing the model and tokenizer.

```bash
python -m pip install -e '.[curriculum,train]'
MODEL=/path/to/local-model
RUN=runtime/coding

aevolve generate --domain coding --out "$RUN/bank"
aevolve sample --model "$MODEL" --bank "$RUN/bank/train.json" \
  --device cuda --seed 10 --k 8 --out "$RUN/answers.jsonl"
aevolve score --bank "$RUN/bank/train.json" --answers "$RUN/answers.jsonl" \
  --purpose calibration --k 8 --out "$RUN/scores.json"
aevolve select --mode overlap --bank "$RUN/bank/train.json" \
  --scores "$RUN/scores.json" --quotas configs/curriculum/coding_expanded.json \
  --seed 42 --out "$RUN/courses"
```

The resulting `plan.json` records which pairs were selected. Train both courses from the same starting weights with the example configuration of 60 updates, 50 prompts per update, and eight completions per prompt.

```bash
for arm in difficulty structure; do
  aevolve train --model "$MODEL" --course "$RUN/courses/$arm.json" \
    --config configs/curriculum/grpo.json --out "$RUN/$arm"
done
```

Use `aevolve feedback` to inspect the training trajectories and `aevolve compare` to compare scored runs on the same held-out questions. Run `aevolve --help` for all commands.

## Core modules

| Module | Role |
| --- | --- |
| [Curriculum](https://github.com/candyx1/Aevolve/tree/refactor/multidomain-curricula/src/Aevolve/curriculum) | Paired task generators, calibration, matching, and course selection |
| [Training](https://github.com/candyx1/Aevolve/tree/refactor/multidomain-curricula/src/Aevolve/training) | GRPO updates, checkpointing, and trajectory logging |
| [Evaluation](https://github.com/candyx1/Aevolve/tree/refactor/multidomain-curricula/src/Aevolve/evaluation) | Math verification, program execution, and paired comparisons |
| [BabyAI](https://github.com/candyx1/Aevolve/tree/refactor/multidomain-curricula/src/Aevolve/babyai) | Visual policies, planner supervision, and episode replay |

Released under the [Apache License 2.0](LICENSE).
