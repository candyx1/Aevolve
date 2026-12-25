"""Immutable task/candidate versions with actual V8 demo and reference wiring."""

import json
from copy import deepcopy
from difflib import SequenceMatcher
from pathlib import Path

from Aevolve.core.io import freeze, read, stable_hash
from Aevolve.data.generation import GenerationContext
from Aevolve.data.leakage import canonical

FIELDS = (
    "task_hash",
    "problem",
    "expected_answer",
    "teacher_solution",
    "family_id",
    "rewrite_rationale",
    "leaf_necessity",
    "difficulty_hypothesis",
)
SCHEMA = dict(
    type="object",
    properties={k: dict(type="string", minLength=1) for k in FIELDS},
    required=list(FIELDS),
    additionalProperties=False,
)
BATCH_SCHEMA = dict(
    type="object",
    properties=dict(candidates=dict(type="array", items=SCHEMA)),
    required=["candidates"],
    additionalProperties=False,
)
INSTRUCTION = (
    "Create a new mathematical short-answer problem for the specified weak leaf. "
    "Use the anchor only for mathematical ideas and broad problem types. Change the "
    "condition-goal structure, object configuration, numerical template and solution skeleton; "
    "the anchor solution must not transfer by substitution. Include a complete proof and "
    "a unique expected answer. Explain structural differences in rewrite_rationale. "
    "The leaf must be necessary. Difficulty is a hypothesis, measured later by student K16. "
    "Do not claim independent verification. Return the requested JSON only; do not run tools "
    "or modify files. Never copy demonstration solutions or any protected problem."
)


class AuthoringBank:
    def __init__(self, root, demos, anchors, protected, pool, *, policy="embedding_only"):
        if policy not in {"embedding_only", "strict_family"}:
            raise ValueError("Declare the generation review policy")
        self.root = Path(root)
        self.policy = policy
        self.context = GenerationContext(
            demos,
            anchors,
            protected,
            pool_identity=stable_hash(demos),
            protected_policy="obvious_copy" if policy == "embedding_only" else "lexical_family",
        )
        self.context.references.extend(
            dict(
                reference="pool:" + row["problem_id"],
                scope="historical_pool",
                problem=row["problem"],
                family_id=row.get("family_id"),
                cluster_id=row.get("cluster_id"),
            )
            for row in pool
        )
        freeze(
            self.root / "inputs.json",
            dict(
                demos=demos,
                anchors=anchors,
                protected=protected,
                pool=pool,
                policy=policy,
                semantic_veto=False,
                embedding_threshold=0.97,
                family_veto=policy == "strict_family",
                cluster_controls="Frozen diagnostics; no implicit cluster veto",
            ),
        )

    def candidates(self):
        return [read(p) for p in sorted((self.root / "candidates").glob("*.json"))]

    def references(self, *, exclude=()):
        return self.context.references + [
            dict(
                reference="candidate:" + r["problem_id"],
                problem=r["problem"],
                scope="cumulative",
                family_id=r["family_id"],
            )
            for r in self.candidates()
            if r["problem_id"] not in exclude
        ]

    def task(self, anchor, leaf, serial, seed, *, previous=None, feedback=None):
        prepared = self.context.request(leaf["skill_id"], seed, INSTRUCTION)
        references = self.references(exclude=[previous["problem_id"]] if previous else [])
        row = dict(
            anchor_id=anchor["problem_id"],
            primary_skill_id=leaf["skill_id"],
            serial=serial,
            leaf=leaf,
            seed=seed,
            anchor=dict(problem=anchor["problem"]),
            demos=prepared["audit"],
            previous=previous,
            feedback=feedback,
            reference_hash=stable_hash(references),
            reference_scope={
                scope: sum(r["scope"] == scope for r in references)
                for scope in sorted({r["scope"] for r in references})
            },
            review_policy=self.policy,
        )
        row["messages"] = [
            dict(role="system", content=prepared["system"]),
            dict(
                role="user",
                content=json.dumps(
                    dict(
                        leaf=leaf,
                        anchor=row["anchor"],
                        demonstrations=json.loads(prepared["user"])["demonstrations"],
                        previous=previous,
                        feedback=feedback,
                    ),
                    ensure_ascii=False,
                ),
            ),
        ]
        row["task_hash"] = stable_hash(row)
        freeze(self.root / "tasks" / (row["task_hash"] + ".json"), row)
        freeze(self.root / "references" / (row["task_hash"] + ".json"), references)
        return row

    def submit(self, task, value, *, author_evidence):
        if read(self.root / "tasks" / (task["task_hash"] + ".json")) != task:
            raise ValueError("Task changed")
        if stable_hash({k: v for k, v in task.items() if k != "task_hash"}) != task["task_hash"]:
            raise ValueError("Invalid task hash")
        if set(value) != set(FIELDS) or any(
            not isinstance(value[k], str) or not value[k].strip() for k in FIELDS
        ):
            raise ValueError("Missing candidate fields")
        if value["task_hash"] != task["task_hash"]:
            raise ValueError("Reply belongs to another task version")
        for field in ("problem", "teacher_solution", "expected_answer"):
            if any(ord(char) < 32 and char not in "\n\t\r" for char in value[field]):
                raise ValueError("Invalid mathematical text control character")
        row = dict(
            deepcopy(value),
            primary_skill_id=task["primary_skill_id"],
            parent_id=task["anchor_id"],
            revision_of=task["previous"]["problem_id"] if task["previous"] else None,
            author_evidence=author_evidence,
            demo_ids=task["demos"]["demo_ids"],
            demo_seed=task["seed"],
            demo_pool_identity=task["demos"]["pool_identity"],
        )
        row["problem_id"] = "candidate_" + stable_hash(row)[:32]
        row["candidate_binding"] = stable_hash(row)
        freeze(self.root / "candidates" / (row["problem_id"] + ".json"), row)
        return row

    def screen(self, row):
        saved = self.root / "screens" / (row["problem_id"] + ".json")
        refs_file = self.root / "screen_references" / (row["problem_id"] + ".json")
        if saved.exists():
            result, refs = read(saved), read(refs_file)
            if result["candidate_binding"] != row["candidate_binding"] or result[
                "reference_hash"
            ] != stable_hash(refs):
                raise ValueError("Changed screen binding")
            return result, refs
        previous = set()
        parent = row.get("revision_of")
        while parent:
            previous.add(parent)
            parent = read(self.root / "candidates" / (parent + ".json")).get("revision_of")
        refs = self.references(exclude=previous | {row["problem_id"]})
        obvious = [
            r["reference"]
            for r in refs
            if canonical(r["problem"]) == canonical(row["problem"])
            or SequenceMatcher(
                None, canonical(r["problem"]), canonical(row["problem"]), autojunk=False
            ).ratio()
            >= 0.985
        ]
        families = [r["reference"] for r in refs if r.get("family_id") == row["family_id"]]
        result = dict(
            passed=not obvious and (self.policy != "strict_family" or not families),
            obvious_copy_hits=obvious,
            family_hits=families,
            policy=self.policy,
            reference_hash=stable_hash(refs),
            candidate_binding=row["candidate_binding"],
            embedding_pending=True,
            mathematical_novelty_certified=False,
        )
        freeze(refs_file, refs)
        freeze(saved, result)
        return result, refs


def batch_prompt(tasks):
    if len({task["task_hash"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate tasks")
    return (
        INSTRUCTION
        + "\nProduce exactly one candidate per task_hash, in the given order.\n"
        + json.dumps(
            [dict(task_hash=t["task_hash"], messages=t["messages"]) for t in tasks], ensure_ascii=False
        )
    )
