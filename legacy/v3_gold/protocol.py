from __future__ import annotations

import hashlib
from pathlib import Path

from .contracts import stable_hash

DEPENDENCY_SEMANTICS = """Skill labels A and B are fixed by lineage.skill_a and lineage.skill_b.
They are NOT solver A/B, not the order in which a solution mentions a skill,
and must never be swapped to fit the requested hypothesis.
A_TO_B: a substantive output of skill A is an input needed by skill B.
B_TO_A: a substantive output of skill B is an input needed by skill A.
JOINT: an integrated coupling of both skills that is not merely one of the
above serial flows. Two independent exercises joined by multiplication are
not sufficient. A standard count-then-probability ratio remains A_TO_B.
For COMB_ENUM=A and PROBABILITY=B, counting favorable/total outcomes then
dividing is A_TO_B, even if the solution defines a sample space first.
It does not establish B_TO_A or JOINT. A B_TO_A claim requires a probability
result to supply a substantive input to a later combinatorial task; merely
naming a random process or checking a count with probability is insufficient.
The certificate is a claim, not evidence that the requested flow occurred.
"""


def semantic_source_fingerprint() -> str:
    """Hash actual evaluation/prompt sources; normalize checkout line endings."""
    root = Path(__file__).resolve().parent
    names = (
        "parsing.py", "equivalence.py", "consensus.py", "contracts.py",
        "verifier_adapter.py", "protocol.py", "prompts.py", "pipeline.py",
        "replay.py", "supervision.py",
        "../regenerate_v3_runtime.py",
    )
    return stable_hash({
        name: hashlib.sha256((root / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
        for name in names
    })
