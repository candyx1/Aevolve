"""CPU-only generation-effect checks; frozen anchors are not mutable in R6.1."""
from types import SimpleNamespace

from ..regenerate_v3_runtime import _proposal_prompt, _program_hypothesis
from .contracts import stable_hash

ACTIVE_FIELDS = {
    "synthesis": {"constructors"},
    "representation": {"mode"},
    "reasoning": {"depth_band"},
}


def generation_effect(parent, child, context=None):
    """Render actual prompts. Without context, factor out identical frozen inputs.

    The current renderer concatenates context/anchor text independently of the
    program. Empty common inputs therefore preserve equality of program effects.
    Smoke additionally supplies the real frozen context and anchor records.
    """
    if context is None:
        context = SimpleNamespace(lineage_id="frozen", weakness_ids=("A", "B"),
                                  weakness_description="frozen")
        bundles = [SimpleNamespace(bundle_id="frozen", skill_a_anchor_ids=(), skill_b_anchor_ids=())]
        records = {}
    else:
        from ..anchors.core import read_jsonl
        from ..anchors.schema import AnchorBundle, AnchorRecord
        records = {r.problem_id: r for r in read_jsonl(context.anchor_dataset_path, AnchorRecord)}
        available = {b.bundle_id: b for b in read_jsonl(context.anchor_bundle_manifest, AnchorBundle)}
        bundles = [available[k] for k in context.evaluation_bundle_ids]
        if not bundles:
            raise ValueError("V3 requires frozen anchor bundles")
    def inputs(program):
        return [stable_hash({"bundle_id": bundles[i % len(bundles)].bundle_id,
            "prompt": _proposal_prompt(program, context, bundles[i % len(bundles)],
                                       records, _program_hypothesis(program), i)})
            for i in range(program.output.attempted_candidates)]
    before, after = inputs(parent), inputs(child)
    changed = sum(a != b for a, b in zip(before, after)) + abs(len(before)-len(after))
    return {"status": "GENERATION_CHANGED" if changed else "MUTATION_NO_EFFECT",
            "changed_slots": changed, "parent_input_hashes": before, "child_input_hashes": after}


def validate_effect(parent, child):
    effect = generation_effect(parent, child)
    if not effect["changed_slots"]:
        raise ValueError("MUTATION_NO_EFFECT: editor inputs and frozen anchors are unchanged")
    before, after = parent.model_dump(mode="json"), child.model_dump(mode="json")
    for block in before:
        if before[block] == after[block]:
            continue
        fields = ACTIVE_FIELDS.get(block, set())
        if not fields or any(before[block][k] != after[block][k] for k in before[block] if k not in fields):
            raise ValueError("INACTIVE_GENERATION_FIELD: " + block)
    return effect
