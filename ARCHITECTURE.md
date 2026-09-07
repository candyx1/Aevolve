# Architecture

## Four roles

- **Optimizer:** transforms a structured generation rule using aggregate and per-slot feedback; it does not edit the evaluator or train the target.
- **Editor:** executes the rule with a fixed problem parent and skill anchors, producing a proposed new problem.
- **Verifier/gold:** two blind solutions establish answer agreement; visible solution trajectories support skills, and a separate relation review compares parent/child mechanisms.
- **Target:** solves only the new problem under a fixed sampling protocol, without the gold answer or optimizer feedback.

The current example lineage combines enumeration and probability. Each generation request uses one problem parent and four skill examples (two per skill). `GeneratorProgram` is the optimized object; `LineageContext` holds external frozen inputs. The two-round runner is an explicit sequential diagnostic, not a population-scale search.

## Rule editing

`ProgramPatch` replaces one active block, checks the old value, rejects no-ops and multi-block changes, and verifies that editor input changes. Active controls are COMPOSE with A_TO_B/B_TO_A/JOINT, symbolic/verbal/mixed representation, and low/medium/high reasoning depth. These are prompt-level controls, not formal guarantees of generated difficulty.

Relations RELATED_VALID and TOO_CLOSE can contribute reward; exact duplicates and DRIFTED cannot. Historical schema novelty fields should not be read as proof of genuinely novel structure. Returning to a recent rule requires historical metric evidence. Protected PREFERRED slots can use their prior effective rule, so both global and per-slot rules matter for reproduction.

## Behavioral difficulty

With K=8 attempts, let m be completed and judgeable responses and k correct responses. Completion is m/8; conditional solve rate is p=k/m. Classification requires at least six completed responses and resolved judgment. Broad acceptance is [0.125,0.875], with PREFERRED [0.25,0.75]. Failed generation slots remain in the batch denominator.

Distance to the preferred band is d(p)=max(0.25-p,0,p-0.75). Signed movement compares each generated child with the fixed original problem parent, not necessarily the previous round's child. Report both broad yield and preferred retention to avoid hiding regressions.

## KBU and gradients

For normalized answer frequencies q_c among m valid answers, KBU is `-sum(q_c log(q_c))/log(m)`. Identical answers give zero and all-distinct answers give one. Entropy is not correctness; varied wrong answers may have high entropy. The diagnostic uses valid responses while the outer trace preserves failures.

For candidate i, loss is the mean next-token negative log probability of its fixed teacher response, conditioned on the question and teacher response prefix. Prompt tokens are masked. The candidate gradient g_i differentiates this loss with respect to trainable LoRA parameters only. Probe gradient g_P averages the per-probe gradients with equal question weight.

The worker records cosine `dot(g_i,g_P)/(norm(g_i)*norm(g_P)+epsilon)`, the inner product and both norms. A small plain gradient step predicts probe loss change approximately `-learning_rate*dot(g_i,g_P)`. Positive alignment is a local proxy, not demonstrated generation accuracy gain. This worker measures initialization gradients without optimizer steps, and is not a full LESS training-trajectory reproduction.

## Trace and reproducibility

Raw calls retain requests, visible responses and termination status. Candidate traces retain counts, answers, eligibility and difficulty. Pair traces retain parent/child identity, relation and movement. Compact feedback passes diagnostic information to the optimizer and only the relevant slot information to the editor. It is not access to hidden model reasoning.

Caches bind inputs, protocols and worker/checkpoint identities. Checkpoint metadata hashes are not full weight hashes. Datasets, prompts, sampling, parsing and software changes can invalidate comparison. Independent test questions stay separate from probe-based selection and are not simplified in response to difficulty feedback.
