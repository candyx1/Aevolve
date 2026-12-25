# Aevolve

Aevolve evolves structured mathematical problem-generation rules using four roles: optimizer, editor, verifier/gold, and target. This source distribution focuses on the current REGENERATE/R6.2 workflow: anchored generation, target retesting, sequential optimizer mutations, and static KBU/gradient diagnostics, with unit tests and the locally adapted OpenEvolve engine.

## What is optimized?

`GeneratorProgram` describes generation rules. The optimizer emits one typed `ProgramPatch`; the editor generates new problems from frozen problem parents and skill examples. Verifier/gold checks answer and solution evidence, and repeated target responses measure behavioral difficulty. Rules, generated questions and target parameters are distinct objects.

Current R6.2 active fields are `synthesis.constructors`, `representation.mode`, and `reasoning.depth_band`. The runtime includes direction-free relation checks, slot feedback, cycle evidence checks, and PREFERRED-slot protection. Static KBU and LoRA-gradient diagnostics are separate from model training. See [ARCHITECTURE.md](ARCHITECTURE.md).

## Install

Python 3.11+ is required. Run GPU experiments on Linux or a compatible WSL2/NVIDIA installation.

```bash
conda create -n ai4ai python=3.11 pip -y
conda activate ai4ai
cd /path/to/Aevolve
python -m pip install -e .
python -m pip install -e ./openevolve
```

For the HF gradient worker, first install the PyTorch build appropriate for your GPU, then `python -m pip install -e '.[gradient]'`. Install vLLM in a separate environment; launch scripts default to `vllm-cu128`. The environment name does not enforce a CUDA runtime version. Dependencies are not a full reproduction lockfile.

The repository root maps to Python package `Aevolve` through editable installation. You can then call `python -m Aevolve.v3_gold.r62_probe12 --help` from any directory. For scripts, set `AEVOLVE_ROOT` to this checkout and adjust the model/data paths.

## Included and excluded

Included: framework code, regression tests, launchers, an example configuration and the vendored OpenEvolve engine with its license.

Excluded: experiment artifacts, datasets, private live configuration, API responses, model weights, environment exports, caches, personal home directories and all Git history. This is a source release; replay scripts require separately supplied prior measurements. No historical result is bundled as a runnable fixture.

EvalTree source is included in the sibling `../EvalTree/` directory. Point `--evaltree-root` to that directory. The SyntheticMath400 snapshot, math anchor datasets and generated EvalTree outputs are not distributed here. Do not interpret package installation as provision of those external inputs. The specialized `r62_probe12` checker is tied to a particular dataset content hash and will reject other snapshots; it is a historical protocol utility, not a general probe selector.

## Configuration

Copy `r6_live.example.json` to ignored `r6_live.json` and replace the absolute input/model paths. Set API credentials through the named environment variables in `.env.example`; do not commit populated credentials. The example sets `allow_paid_api=false`. Some launchers explicitly authorize API evaluation; review the intended entry point before running it.

Model names in historical adapters/examples are configurable defaults, not guarantees of provider availability. Managed target services currently include four-GPU experiment profiles; single-GPU machines need a matching endpoint/GPU configuration. Old copied checkpoint metadata fingerprints may change: do not bypass identity checks to mix cached measurements.

## Entry points

| Task | Entry point |
|---|---|
| Anchor pool construction from external data | `run_anchor_pool_4gpu.sh` |
| Live behavioral evaluation | `run_r6_live.sh` |
| Anchored generation | `run_r62_anchored.sh` |
| Pro editor generation | `run_r62_pro_editor.sh` |
| First Llama optimizer mutation | `run_r62_llama_iteration.sh` |
| Llama target, four replicas | `run_r62_llama8b_retest.sh` |
| Configurable target retest | `run_r62_target_retest.sh` |
| Cached relation reassessment | `run_r62_relation_replay.sh` |
| Two sequential optimizer mutations | `run_r62_llama_two_rounds.sh` |
| Cached target format replay | `run_r62_target_offline.sh` |
| Static KBU/gradient, followed by test | `run_r62_static_utility.sh` |
| Test-only continuation | `STATIC_STAGE=test bash run_r62_static_utility.sh` |

These are experiment runners with external input prerequisites, not download-and-run demos. Use CLI `--help` for Python arguments. Set model, context, dataset, output and GPU fields to your installation before evaluation.

## Maintained workflow and shared modules

The main optimization entry is `run_r62_llama_two_rounds.sh`; static utility is evaluated by `run_r62_static_utility.sh`. The first-round, anchored-generation and target-retest entries are retained to prepare their inputs. Each entry supports configured input/output locations; historical default artifact paths are placeholders for independently supplied measurements.

Superseded V1 training/search, V3 reliability/replay, V4 utility and R5 NLL diagnostic launchers have been removed. Modules with earlier version names remain where the current workflow or package exports depend on them. In particular, `v1_gradient_worker.py` implements the current static LoRA-gradient worker, `r61_optimizer.py` implements the optimizer protocol, and `regenerate_v3_runtime.py` supplies generation/verification infrastructure. Version prefixes do not identify independent runnable experiments.

## Tests

From the parent directory of a checkout named `Aevolve`, or after editable installation:

```bash
python -m unittest Aevolve.test_r62_static_utility Aevolve.test_r62_cycle_protection Aevolve.test_r61_optimizer
```

The exact-reference test skips when the separately supplied SyntheticMath400 dataset is absent. Other historical integration tests may require external fixtures. Unit tests mock model calls; installing dependencies does not itself invoke paid APIs or run training.

## License and provenance

Aevolve is distributed under [Apache-2.0](LICENSE). The OpenEvolve engine is vendored with local integration changes; retain its [license](openevolve/LICENSE) and see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This repository grants no license to separately obtained datasets or model weights.
