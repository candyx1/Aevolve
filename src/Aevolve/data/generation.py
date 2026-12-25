"""Auditable generation requests and cumulative reference gates.

Ports the V8 statement-only demonstration pattern and DGPE reference scan.
Mathematical review remains mandatory; lexical checks do not prove novelty.
"""

import json
from collections import Counter
from copy import deepcopy

from Aevolve.core.io import stable_hash

from .diversity import demos_for, reference_scan


class GenerationContext:
    def __init__(
        self, demos, anchors, evaluation, accepted=(), *, pool_identity, protected_policy="lexical_family"
    ):
        self.demos = deepcopy(list(demos))
        anchors, evaluation, accepted = (deepcopy(list(rows)) for rows in (anchors, evaluation, accepted))
        if stable_hash(self.demos) != pool_identity:
            raise ValueError("Frozen demo pool identity differs")
        self.pool_identity = pool_identity
        protected = [
            dict(
                reference="evaluation:" + row["problem_id"],
                problem=row["problem"],
                scope="evaluation",
                family_id=row.get("family_id"),
            )
            for row in evaluation
        ]
        if protected_policy not in {"lexical_family", "obvious_copy"}:
            raise ValueError("Unknown protected-demo policy")
        from .leakage import canonical

        overlaps = any(
            canonical(row["problem"]) == canonical(ref["problem"]) for row in self.demos for ref in protected
        )
        if protected_policy == "lexical_family":
            overlaps = overlaps or any(
                reference_scan(row["problem"], protected)["status"] != "PASS"
                or any(row.get("family_id") and row["family_id"] == ref.get("family_id") for ref in protected)
                for row in self.demos
            )
        if overlaps:
            raise ValueError("Demo/evaluation overlap")
        self.references = []
        for scope, rows in [
            ("demo", self.demos),
            ("anchor", anchors),
            ("evaluation", evaluation),
            ("cumulative", accepted),
        ]:
            for row in rows:
                self.references.append(
                    dict(
                        reference=scope + ":" + row["problem_id"],
                        problem=row["problem"],
                        scope=scope,
                        family_id=row.get("family_id"),
                        cluster_id=row.get("cluster_id"),
                    )
                )
        self.batch = []

    def request(self, feature, seed, instruction):
        if stable_hash(self.demos) != self.pool_identity:
            raise ValueError("Frozen demo pool changed")
        sampled = demos_for(self.demos, feature, seed)
        payload = dict(primary_feature=feature, **sampled)
        user = json.dumps(payload, ensure_ascii=False)
        return dict(
            system=instruction + "\n" + sampled["instruction"],
            user=user,
            audit=dict(
                demo_ids=sampled["demo_ids"],
                sampling_seed=seed,
                pool_identity=self.pool_identity,
                reference_hash=stable_hash(self.references + self.batch),
                reference_scope=dict(Counter(r["scope"] for r in self.references + self.batch)),
                protocol="V8_STATEMENT_ONLY_DEMOS_CUMULATIVE_REFERENCE_V1",
            ),
        )

    async def generate_candidate(self, client, feature, seed, instruction, output):
        """Send the actual demo-bearing request; candidate still needs math review."""
        from Aevolve.core.io import freeze, read
        from Aevolve.inference.client import structured

        prepared = self.request(feature, seed, instruction)
        response = await client.chat(
            prepared["system"], prepared["user"], seed=seed, temperature=0.7, max_tokens=2048
        )
        actual = [read(path) for path in client.cache.glob("*.json")]
        actual = [
            row
            for row in actual
            if row.get("request") and stable_hash(row["request"]) == response["request_hash"]
        ]
        if len(actual) != 1 or actual[0]["request"]["messages"] != [
            dict(role="system", content=prepared["system"]),
            dict(role="user", content=prepared["user"]),
        ]:
            raise ValueError("Actual generation request differs from frozen demo payload")
        if response["finish_reason"] != "stop":
            raise ValueError("Unfinished generation")
        value = structured(response["text"], strict=True)
        if set(value) != {"problem"} or not isinstance(value["problem"], str) or not value["problem"].strip():
            raise ValueError("Generator must return only a problem statement")
        result = dict(
            problem=value["problem"],
            problem_id=stable_hash(value["problem"]),
            status="CANDIDATE_REQUIRES_INDEPENDENT_MATH_AND_FAMILY_REVIEW",
            request=actual[0]["request"],
            response=response,
            provenance=prepared["audit"],
            reference_scan=reference_scan(value["problem"], self.references + self.batch),
        )
        freeze(output, result)
        return result

    def screen(self, candidate):
        refs = self.references + self.batch
        scan = reference_scan(candidate["problem"], refs)
        family = candidate.get("family_id")
        cluster = candidate.get("cluster_id")
        collisions = [r["reference"] for r in refs if family and r.get("family_id") == family]
        return dict(
            **scan,
            family_collisions=collisions,
            cluster_reference_count=sum(bool(cluster) and r.get("cluster_id") == cluster for r in refs),
            mathematical_review_required=True,
            eligible=scan["status"] == "PASS" and bool(family) and not collisions,
        )

    def admit(self, candidate, review):
        scan = self.screen(candidate)
        if (
            not scan["eligible"]
            or review.get("status") != "PASS_MATHEMATICAL_AND_FAMILY_REVIEW"
            or not review.get("evidence")
        ):
            raise ValueError("Candidate has not passed deduplication and mathematical family review")
        self.batch.append(
            dict(
                reference="batch:" + candidate["problem_id"],
                problem=candidate["problem"],
                scope="current_batch",
                family_id=candidate["family_id"],
                cluster_id=candidate.get("cluster_id"),
            )
        )
        return scan

    def commit_round(self):
        self.references.extend(dict(row, scope="cumulative") for row in self.batch)
        self.batch.clear()
