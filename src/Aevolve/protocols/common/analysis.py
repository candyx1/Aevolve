"""Normalize the existing frozen four-arm analysis plan without guessing contrasts."""

import re

from Aevolve.core.io import read


def analysis_plan(spec):
    plan = read(spec.run_root / "analysis_plan.json")
    if plan["version"] != "FOURARM_FIXED_ENDPOINT_AND_DIFFICULTY_TRAJECTORY_V1":
        raise ValueError("Unsupported analysis protocol; add an explicit adapter")
    if plan["benchmark_weights"] != {"math500": 500, "omni600": 600} or plan["bootstrap"]["seed"] != 20261027:
        raise ValueError("Frozen bootstrap protocol differs")
    primary = []
    for description in plan["primary_contrasts"]:
        match = re.fullmatch(r"([\w.-]+) minus ([\w.-]+) at E(\d+)", description)
        if not match or not {match[1], match[2]} <= set(spec.arms) or int(match[3]) not in spec.epochs:
            raise ValueError("Invalid frozen primary contrast")
        primary.append((f"{match[1]}_E{match[3]}", f"{match[2]}_E{match[3]}"))
    if plan["secondary"] != [
        "each model minus initial368",
        "E10 minus E8 per arm",
        "pairwise exploratory observed peaks",
    ]:
        raise ValueError("Unsupported secondary contrast protocol")
    return plan, primary
