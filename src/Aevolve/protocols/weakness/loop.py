"""Resumable diagnose → Codex → embedding → K16 → COMMON → SFT → evaluate.

Model phases use the explicit deployment AVAILABLE_GPUS/TARGET_GPUS/EDITOR_GPUS
and shared configure_resources. Training uses four allowed TRAIN_GPUS. Author
turns are CPU-only. No unrelated process is stopped and no credentials are stored.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path

from Aevolve.authoring.tasks import BATCH_SCHEMA, AuthoringBank, batch_prompt
from Aevolve.authoring.transport import WaitingForAuthor, author
from Aevolve.core.identity import code_identity
from Aevolve.core.io import (
    atomic_json,
    file_hash,
    freeze,
    jsonl,
    locked,
    read,
    stable_hash,
    write_jsonl,
)
from Aevolve.data.leakage import canonical
from Aevolve.evaluation.fixed_grid import component_scores, paired_contrast, read_export

from .operations import Operations
from .skills import leaf_comparison, validate_labels
from .spec import SAFE_NAME, WeaknessSpec

PROTOCOL = "WEAKNESS_AUTHOR_TRAIN_FEEDBACK_V1"


def load_config(path, workspace):
    value = read(path)
    workspace = Path(workspace).resolve()
    required = {
        "version",
        "protocol",
        "name",
        "run_root",
        "inputs",
        "models",
        "author",
        "generation",
        "training",
        "evaluation",
        "prompts",
    }
    if set(value) != required or value["version"] != 1 or value["protocol"] != PROTOCOL:
        raise ValueError("Unsupported complete-loop configuration")
    if not isinstance(value["name"], str) or not SAFE_NAME.fullmatch(value["name"]):
        raise ValueError("Invalid experiment name")

    def resolve(p):
        if not isinstance(p, str) or not p.strip():
            raise ValueError("Empty input path")
        path = Path(p).expanduser()
        return str(path.resolve() if path.is_absolute() else (workspace / path).resolve())

    value["run_root"] = resolve(value["run_root"])
    if set(value["inputs"]) != {"questions", "tree", "labels", "training_pool", "pool_labels", "demos"}:
        raise ValueError("Declare questions/tree/labels/pool/pool_labels/demos")
    value["inputs"] = {k: resolve(p) if p else None for k, p in value["inputs"].items()}
    if set(value["models"]) != {"BASE", "E5"}:
        raise ValueError("Explicit BASE and E5 models required")
    value["models"] = {k: resolve(p) for k, p in value["models"].items()}
    value["training"]["template"] = resolve(value["training"]["template"])
    value["prompts"] = resolve(value["prompts"])
    reuse = value["evaluation"].get("reuse", {})
    if set(reuse) - {"BASE", "E5"}:
        raise ValueError("Only BASE/E5 diagnostic exports may be reused")
    value["evaluation"]["reuse"] = {k: resolve(p) for k, p in reuse.items()}
    counts = value["evaluation"]["counts"]
    if counts not in ({"math500": 500, "omni600": 600}, {"math500": 1500, "omni600": 1500}):
        raise ValueError("Use frozen MATH/OMNI1100 or3000; no UTILITY")
    if value["evaluation"]["seed_indices"] != list(range(8, 24)):
        raise ValueError("This loop fixes final evaluation to K16 seeds8..23")
    g = value["generation"]
    if (
        any(type(g[k]) is not int or g[k] < 1 for k in ("target", "batch_size", "max_rounds", "max_skills"))
        or g["policy"] not in {"embedding_only", "strict_family"}
        or value["author"]["batch_size"] < 1
        or value["author"].get("concurrency", 1) < 1
        or value["author"]["mode"] not in {"codex", "mailbox"}
    ):
        raise ValueError("Invalid bounded generation budget")
    if (
        type(g["min_skill_questions"]) is not int
        or g["min_skill_questions"] < 1
        or not 0 <= g["max_skill_accuracy"] <= 1
        or type(g["seed"]) is not int
        or value["author"].get("timeout_seconds", 900) <= 0
        or value["author"].get("format_attempts", 3) < 1
    ):
        raise ValueError("Invalid skill thresholds or author budget")
    t = value["training"]
    epochs = t["epochs"]
    if (
        type(epochs) is not int
        or epochs < 1
        or not t["checkpoint_epochs"]
        or any(type(e) is not int or not 1 <= e <= epochs for e in t["checkpoint_epochs"])
        or t["checkpoint_epochs"] != sorted(set(t["checkpoint_epochs"]))
        or t["checkpoint_epochs"][-1] != epochs
        or t["learning_rate"] != 1e-6
    ):
        raise ValueError("Predeclare the final epoch and retained checkpoints")
    return value


class Experiment:
    def __init__(self, config, deployment, *, operations=None):
        self.config = config
        self.root = Path(config["run_root"])
        self.deployment = deepcopy(deployment)
        if operations is None:
            from Aevolve.inference.resources import resolve_spec

            self.deployment["roles"] = {k: resolve_spec(v) for k, v in deployment.get("roles", {}).items()}
        self.ops = operations or Operations(self.deployment, config["evaluation"]["counts"])

    def state(self, stage, **extra):
        value = dict(protocol=PROTOCOL, stage=stage, **extra)
        atomic_json(self.root / "status.json", value)
        return value

    def initialize(self):
        from Aevolve.inference.identity import checkpoint_fingerprint

        c = self.config
        source_paths = [p for p in c["inputs"].values() if p] + [c["prompts"], c["training"]["template"]]
        contract = dict(
            config=c,
            deployment=self.deployment,
            source_sha256={p: file_hash(p) for p in source_paths},
            model_identity={k: checkpoint_fingerprint(Path(p)) for k, p in c["models"].items()},
            code_identity=code_identity(),
        )
        if read(c["training"]["template"])["model_identity"] != contract["model_identity"]["E5"]:
            raise ValueError("Training template must initialize from the declared E5")
        if (
            isinstance(self.ops, Operations)
            and Path(self.deployment["initial_model"]).resolve() != Path(c["models"]["E5"]).resolve()
        ):
            raise ValueError("Deployment initial_model must match the declared E5")
        freeze(self.root / "experiment.json", contract)
        questions = read(c["inputs"]["questions"])
        tree = read(c["inputs"]["tree"])
        pool = read(c["inputs"]["training_pool"])
        demos = read(c["inputs"]["demos"])
        if Counter(q["cohort"] for q in questions) != c["evaluation"]["counts"] or len(
            {q["question_id"] for q in questions}
        ) != len(questions):
            raise ValueError("Question universe differs from declared counts")
        if not pool or len({q["problem_id"] for q in pool}) != len(pool):
            raise ValueError("Empty or duplicate training pool")
        if any(len(tree["nodes"][s]["path"]) != 3 for s in tree["leaves"]):
            raise ValueError("Expected fixed three-layer tree")
        protected = {canonical(q["problem"]) for q in questions}
        if any(canonical(q["problem"]) in protected for q in demos):
            raise ValueError("Protected demonstration")
        for name, rows in [
            ("questions", questions),
            ("tree", tree),
            ("training_pool", pool),
            ("demos", demos),
        ]:
            freeze(self.root / "inputs" / (name + ".json"), rows)
        for name in ("labels", "pool_labels"):
            if c["inputs"][name]:
                rows = (
                    list(jsonl(c["inputs"][name]))
                    if c["inputs"][name].endswith(".jsonl")
                    else read(c["inputs"][name])
                )
                freeze(self.root / "inputs" / (name + ".json"), rows)
        return contract

    def evaluate(self, model, questions, path, *, label, kind="benchmark", seeds=None):
        reuse = self.config["evaluation"].get("reuse", {}).get(label) if kind == "benchmark" else None
        return self.ops.evaluate(
            model,
            questions,
            path,
            label=label,
            kind=kind,
            **(dict(reuse=reuse) if reuse else {}),
            seeds=seeds if seeds is not None else self.config["evaluation"]["seed_indices"],
        )

    def labels(self, name, questions, tree):
        p = self.root / "inputs" / (name + ".json")
        if p.exists():
            labels = read(p)
        else:
            labels = self.ops.attribute(questions, tree, self.root / "attribution" / name)
            freeze(p, labels)
        validate_labels(questions, tree, labels)
        freeze(
            self.root / "inputs" / (name + "_binding.json"),
            dict(
                labels_sha256=file_hash(p),
                questions_sha256=stable_hash(questions),
                tree_sha256=stable_hash(tree),
                provided=self.config["inputs"][name] is not None,
            ),
        )
        return labels

    def run(self):
        with locked(self.root, "controller.lock"):
            self.initialize()
            if (self.root / "complete.json").exists():
                result = read(self.root / "complete.json")
                if any(
                    file_hash(self.root / name) != result[key]
                    for name, key in [
                        ("report.json", "report_sha256"),
                        ("next_round_feedback.json", "feedback_sha256"),
                    ]
                ):
                    raise ValueError("Completed report or feedback changed")
                return result
            return self.execute()

    def execute(self):
        c = self.config
        root = self.root
        g = c["generation"]
        questions = read(root / "inputs/questions.json")
        tree = read(root / "inputs/tree.json")
        self.state("DIAGNOSE")
        arms = {}
        bindings = {}
        for label, model in c["models"].items():
            arms[label], bindings[label] = self.evaluate(
                model, questions, root / "diagnostics" / label, label=label
            )
        labels = self.labels("labels", questions, tree)
        leaves = leaf_comparison(
            questions,
            tree,
            labels,
            arms,
            min_questions=g["min_skill_questions"],
            maximum_accuracy=g["max_skill_accuracy"],
        )
        targets = [
            r
            for r in leaves
            if r["weakness_review_candidate"] and (not g.get("skills") or r["skill_id"] in g["skills"])
        ]
        targets = sorted(targets, key=lambda r: (r["accuracies"]["E5"], -r["n_questions"], r["skill_id"]))[
            : g["max_skills"]
        ]
        if not targets:
            raise ValueError("No supported weak leaf; inspect diagnosis instead of inventing a target")
        freeze(root / "targets.json", targets)
        pool = read(root / "inputs/training_pool.json")
        pool_questions = [dict(q, question_id=q["problem_id"], cohort="pool") for q in pool]
        pool_labels = {q["question_id"]: q for q in self.labels("pool_labels", pool_questions, tree)}
        protected = {canonical(q["problem"]) for q in questions}
        anchors = {
            t["skill_id"]: [
                q
                for q in pool
                if t["skill_id"] in pool_labels[q["problem_id"]]["required_leaf_skill_ids"]
                and canonical(q["problem"]) not in protected
            ]
            for t in targets
        }
        if any(not values for values in anchors.values()):
            raise ValueError("No internal training-pool anchor for a selected weak leaf")
        demos = read(root / "inputs/demos.json")
        protected_rows = [dict(q, problem_id=q["question_id"]) for q in questions]
        bank = AuthoringBank(root / "authoring", demos, pool, protected_rows, pool, policy=g["policy"])
        accepted = []
        revisions = []
        for round_index in range(g["max_rounds"]):
            directory = root / "rounds" / f"round_{round_index:02d}"
            if (directory / "complete.json").exists():
                data = read(directory / "complete.json")
                if any(
                    file_hash(directory / (name + ".json")) != data[name + "_sha256"]
                    for name in ("tasks", "accepted", "revisions")
                ):
                    raise ValueError("Completed generation round changed")
                accepted.extend(read(directory / "accepted.json"))
                revisions = read(directory / "revisions.json")
                if len(accepted) >= g["target"]:
                    break
                continue
            self.state("AUTHORING", round=round_index, accepted=len(accepted))
            if (directory / "tasks.json").exists():
                tasks = read(directory / "tasks.json")
            else:
                tasks = []
                for index in range(g["batch_size"]):
                    prior = (
                        revisions[index % len(revisions)] if revisions and index < len(revisions) else None
                    )
                    target = (
                        next(t for t in targets if t["skill_id"] == prior["candidate"]["primary_skill_id"])
                        if prior
                        else targets[index % len(targets)]
                    )
                    choices = anchors[target["skill_id"]]
                    anchor = choices[(round_index * g["batch_size"] + index) // len(targets) % len(choices)]
                    seed = int(stable_hash([g["seed"], round_index, index])[:8], 16)
                    tasks.append(
                        bank.task(
                            anchor,
                            dict(skill_id=target["skill_id"], path=target["path"]),
                            [round_index, index],
                            seed,
                            previous=prior["candidate"] if prior else None,
                            feedback=prior["feedback"] if prior else None,
                        )
                    )
                freeze(directory / "tasks.json", tasks)
            by_leaf = []
            for target in targets:
                members = [t for t in tasks if t["primary_skill_id"] == target["skill_id"]]
                by_leaf.append(
                    [
                        members[i : i + c["author"]["batch_size"]]
                        for i in range(0, len(members), c["author"]["batch_size"])
                    ]
                )
            groups = [group for row in zip_longest(*by_leaf) for group in row if group]

            def write_group(group):
                feedback = ""
                thread_key = group[0]["primary_skill_id"]
                for attempt in range(c["author"].get("format_attempts", 3)):
                    key = stable_hash([[t["task_hash"] for t in group], attempt])
                    try:
                        reply = author(
                            root / "authoring/mailbox",
                            key,
                            batch_prompt(group) + "\n" + feedback,
                            BATCH_SCHEMA,
                            c["author"],
                            thread_key=thread_key,
                        )
                    except WaitingForAuthor as error:
                        return None, str(error)
                    except ValueError as error:
                        feedback = "Correct the previous reply schema: " + str(error)
                        continue
                    try:
                        if len(reply["candidates"]) != len(group) or [
                            r["task_hash"] for r in reply["candidates"]
                        ] != [t["task_hash"] for t in group]:
                            raise ValueError("Author batch lost, reordered or duplicated tasks")
                        return [
                            bank.submit(
                                task, row, author_evidence=dict(transport=c["author"]["mode"], batch_key=key)
                            )
                            for task, row in zip(group, reply["candidates"])
                        ], None
                    except ValueError as error:
                        feedback = "Correct the previous formatting/binding error: " + str(error)
                raise RuntimeError("Author format repairs exhausted for " + thread_key)

            with ThreadPoolExecutor(max_workers=c["author"].get("concurrency", 1)) as executor:
                authored = list(executor.map(write_group, groups))
            waiting = [p for _, p in authored if p]
            if waiting:
                return self.state("WAITING_AUTHOR", round=round_index, requests=waiting)
            candidates = [row for rows, _ in authored for row in rows]
            screened = []
            eligible = []
            revisions = []
            self.state("DEDUPLICATE", round=round_index, candidates=len(candidates))
            for row in candidates:
                screen, refs = bank.screen(row)
                if not screen["passed"]:
                    revisions.append(
                        dict(candidate=row, feedback=dict(reason="FIELDS_OR_OBVIOUS_COPY", screen=screen))
                    )
                    continue
                screened.append(row)
            if screened:
                excluded = {r["problem_id"] for r in candidates}
                for row in candidates:
                    parent = row.get("revision_of")
                    while parent:
                        excluded.add(parent)
                        parent = read(bank.root / "candidates" / (parent + ".json")).get("revision_of")
                refs = bank.references(exclude=excluded)
                result = self.ops.deduplicate(
                    screened, refs, directory / "embedding", root / "embedding_vectors"
                )
                kept = {row["problem_id"] for row in result["kept"]}
                decisions = {row["problem_id"]: row for row in result["decisions"]}
                for row in screened:
                    if row["problem_id"] in kept:
                        eligible.append(row)
                    else:
                        revisions.append(
                            dict(
                                candidate=row,
                                feedback=dict(
                                    reason="EMBEDDING_DUPLICATE", decision=decisions[row["problem_id"]]
                                ),
                            )
                        )
            self.state("CALIBRATE_K16", round=round_index, eligible=len(eligible))
            calibrated = []
            if eligible:
                probe = [dict(row, question_id=row["problem_id"], cohort="candidate") for row in eligible]
                rates, evidence = self.evaluate(
                    c["models"]["E5"],
                    probe,
                    directory / "calibration",
                    label=f"probe_{round_index}",
                    kind="probe",
                    seeds=list(range(16)),
                )
                for row in eligible:
                    hits = round(rates[row["problem_id"]] * 16)
                    measurement = dict(
                        K=16, hits=hits, model_identity=evidence["model_identity"], evidence=evidence
                    )
                    freeze(directory / "measurements" / (row["problem_id"] + ".json"), measurement)
                    if 5 <= hits <= 12:
                        calibrated.append(
                            dict(
                                row,
                                upstream=dict(
                                    source=str(root / "authoring/candidates" / (row["problem_id"] + ".json")),
                                    source_sha256=file_hash(
                                        root / "authoring/candidates" / (row["problem_id"] + ".json")
                                    ),
                                    candidate_binding=row["candidate_binding"],
                                    demo_ids=row["demo_ids"],
                                    demo_seed=row["demo_seed"],
                                    demo_pool_identity=row["demo_pool_identity"],
                                    K=16,
                                    hits=hits,
                                    measurement=measurement,
                                ),
                            )
                        )
                    else:
                        revisions.append(
                            dict(
                                candidate=row,
                                feedback=dict(reason="DIFFICULTY_OUTSIDE_TARGET", measurement=measurement),
                            )
                        )
            freeze(directory / "accepted.json", calibrated)
            freeze(directory / "revisions.json", revisions)
            freeze(
                directory / "complete.json",
                dict(
                    accepted=len(calibrated),
                    revisions=len(revisions),
                    **{
                        name + "_sha256": file_hash(directory / (name + ".json"))
                        for name in ("tasks", "accepted", "revisions")
                    },
                ),
            )
            accepted.extend(calibrated)
            if len(accepted) >= g["target"]:
                break
        if len(accepted) < g["target"]:
            return self.state(
                "GENERATION_BUDGET_EXHAUSTED",
                accepted=len(accepted),
                target=g["target"],
                feedback=str(root / "rounds"),
            )
        if len({row["problem_id"] for row in accepted}) != len(accepted):
            raise ValueError("Duplicate accepted candidates")
        freeze(root / "selected.json", accepted)
        self.state("COMMON_REWRITE", selected=len(accepted))
        verified = self.ops.rewrite(accepted, root / "rewrite", c["models"]["E5"], read(c["prompts"]))
        freeze(root / "verified.json", verified)
        t = c["training"]
        spec = WeaknessSpec(
            c["name"],
            root / "sft",
            root / "storage",
            root / "verified.json",
            root / "inputs/questions.json",
            root / "inputs/tree.json",
            root / "training_labels.jsonl",
            len(verified),
            t["epochs"],
            tuple(t["checkpoint_epochs"]),
            t["learning_rate"],
            g["seed"],
            c["evaluation"]["counts"],
            tuple(c["evaluation"]["seed_indices"]),
        )
        write_jsonl(spec.labels, labels)
        self.state("FULLSFT", samples=len(verified), epochs=t["epochs"])
        final_directory, final_model = self.ops.train(spec, t["template"])
        final_rates, final_binding = read_export(final_directory, questions, c["evaluation"]["seed_indices"])
        if any(b["numerical_signature"] != final_binding["numerical_signature"] for b in bindings.values()):
            raise ValueError("Final and initial numerical protocols differ")
        arms["TRAINED"] = final_rates
        bindings["TRAINED"] = final_binding
        report = dict(
            protocol=PROTOCOL,
            arms={name: component_scores(rates, questions) for name, rates in arms.items()},
            trained_minus_E5=paired_contrast(final_rates, arms["E5"], questions),
            leaves=leaf_comparison(questions, tree, labels, arms),
            bindings=bindings,
            selected=len(accepted),
            verified=len(verified),
            final_model=final_model,
            interpretation="Same-question development comparison; fixed final endpoint; model-assisted overlapping leaves",
        )
        freeze(root / "report.json", report)
        freeze(
            root / "next_round_feedback.json",
            dict(
                model=final_model,
                leaf_results=report["leaves"],
                candidate_feedback=[read(p) for p in sorted((root / "rounds").glob("*/revisions.json"))],
            ),
        )
        freeze(
            root / "complete.json",
            dict(
                stage="COMPLETE",
                report_sha256=file_hash(root / "report.json"),
                feedback_sha256=file_hash(root / "next_round_feedback.json"),
                final_model=final_model,
            ),
        )
        return self.state("COMPLETE", report=str(root / "report.json"), final_model=final_model)
