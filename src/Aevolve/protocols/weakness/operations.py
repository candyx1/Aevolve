"""Real model/training adapters used by the resumable experiment controller.

All managed roles inherit deployment AVAILABLE_GPUS and explicit target/editor
subsets through environment and configure_resources. Training retains its
immutable four-card allocation; phases release only their own processes.
"""

import asyncio
from pathlib import Path

from Aevolve.core.io import freeze
from Aevolve.evaluation.fixed_grid import read_export
from Aevolve.evaluation.payloads import build_payload


class Operations:
    def __init__(self, deployment, benchmark_counts):
        self.deployment = deployment
        self.counts = benchmark_counts

    def role(self, name):
        from Aevolve.inference.resources import resolve_spec

        try:
            return resolve_spec(self.deployment["roles"][name])
        except KeyError:
            raise ValueError("Deployment requires roles." + name) from None

    def evaluate(self, model, questions, directory, *, label, seeds, kind="benchmark", reuse=None):
        from Aevolve.evaluation.fixed_grid import numerical_signature
        from Aevolve.evaluation.runner import model_spec, run_phase

        directory = Path(directory)
        questions = [dict(q, problem_id=q.get("problem_id", q["question_id"])) for q in questions]
        freeze(directory / "questions.json", questions)
        payload = build_payload(
            dict(label=label, arm=label, epoch=0, kind=kind),
            model,
            directory / "questions.json",
            directory,
            seed_indices=seeds,
            benchmark_counts=self.counts,
        )
        if reuse:
            rates, binding = read_export(reuse, questions, seeds)
            expected = numerical_signature(
                dict(
                    model=model_spec(payload, self.deployment),
                    temperature=0.7,
                    top_p=0.95,
                    max_new_tokens=16384,
                    max_model_length=32768,
                    seed_formula="20261020+seed_index*1000003",
                )
            )
            if (
                binding["model_identity"] != payload["model_identity"]
                or binding["numerical_signature"] != expected
            ):
                raise ValueError(
                    "Reuse model/numerical protocol differs; use frozen historical code or re-evaluate"
                )
            freeze(directory / "reuse.json", binding)
            return rates, binding
        for phase in ("raw", "grade"):
            run_phase(payload, phase, self.deployment)
        return read_export(directory, questions, seeds)

    def attribute(self, questions, tree, directory):
        from Aevolve.inference.batch import batch
        from Aevolve.inference.resources import reuse_model_services
        from Aevolve.orchestration.deployment import environment

        schema = dict(
            type="object",
            properties=dict(
                required_leaf_skill_ids=dict(type="array", items=dict(type="string", enum=tree["leaves"])),
                evidence=dict(type="string", minLength=1),
            ),
            required=["required_leaf_skill_ids", "evidence"],
            additionalProperties=False,
        )
        prompt = (
            "Identify only the minimal necessary leaf skills for solving the problem. "
            "Use the supplied fixed tree IDs; do not infer from a student answer or correctness. "
            "Return an empty list when unresolved; multiple indispensable skills may be retained."
        )

        async def execute():
            async with reuse_model_services():
                passes = []
                for index in range(2):
                    jobs = [
                        dict(
                            id=q["question_id"],
                            seed=20261031 + index * 1009,
                            payload=dict(problem=q["problem"], tree=tree),
                        )
                        for q in questions
                    ]
                    results = await batch(
                        self.role("labeler"),
                        Path(directory) / f"pass_{index}",
                        jobs,
                        prompt,
                        schema,
                        max_tokens=2048,
                    )
                    if any(not r["ok"] for r in results):
                        raise RuntimeError("Unresolved attribution call; inspect " + str(directory))
                    if any(
                        len(r["value"]["required_leaf_skill_ids"])
                        != len(set(r["value"]["required_leaf_skill_ids"]))
                        for r in results
                    ):
                        raise ValueError("Duplicate attribution leaf IDs")
                    passes.append({r["id"]: r["value"] for r in results})
                return [
                    dict(
                        question_id=q["question_id"],
                        required_leaf_skill_ids=sorted(
                            set(passes[0][q["question_id"]]["required_leaf_skill_ids"])
                            & set(passes[1][q["question_id"]]["required_leaf_skill_ids"])
                        ),
                        attribution_status="AGREED"
                        if passes[0][q["question_id"]]["required_leaf_skill_ids"]
                        == passes[1][q["question_id"]]["required_leaf_skill_ids"]
                        else "INTERSECTION_MODEL_ASSISTED",
                        evidence=[p[q["question_id"]]["evidence"] for p in passes],
                    )
                    for q in questions
                ]

        with environment(self.deployment, "grade"):
            return asyncio.run(execute())

    def deduplicate(self, rows, references, directory, cache):
        from Aevolve.data.embedding import deduplicate
        from Aevolve.orchestration.deployment import environment

        model = self.role("embedding")
        deployment = dict(
            self.deployment,
            environment=dict(self.deployment["environment"], EDITOR_TP=str(model.get("tp", 1))),
        )
        with environment(deployment, "embedding"):
            return asyncio.run(deduplicate(rows, references, model, directory, cache=cache))

    def rewrite(self, rows, directory, model, prompts):
        from transformers import AutoTokenizer

        from Aevolve.data.rewrite import reconstruct
        from Aevolve.orchestration.deployment import environment

        tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
        with environment(self.deployment, "grade"):
            teacher = self.role("teacher")
            verifier = self.role("verifier") if "verifier" in self.deployment.get("roles", {}) else teacher
            return asyncio.run(reconstruct(rows, teacher, verifier, directory, tokenizer, prompts))

    def train(self, spec, template):
        from .pipeline import prepare, run

        if not (spec.run_root / "preparation_receipt.json").exists():
            prepare(spec, self.deployment, template, resume_preparation=True)
        result = run(spec, self.deployment)
        return result["evaluation"], result["final_export"]["model"]
