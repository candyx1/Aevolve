from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, replace
from typing import Any, Mapping, Sequence

from .v1_genome import parse_v1_genome, serialize_v1_genome
from .v1_schema import (
    V1Operator,
    V1Target,
    WeaknessEditProgram,
    branch_defaults,
    v1_fingerprint,
    validate_v1_lineage,
)


def _regenerate_dispatch(name: str):
    if os.environ.get("AEVOLVE_PROGRAM_SCHEMA") != "REGENERATE_ONLY_V1":
        return None
    from . import regenerate_patch

    return getattr(regenerate_patch, name)


TYPED_MUTATIONS = frozenset(
    {
        "SET_OPERATOR_MODE",
        "SET_OPERATOR_STRENGTH",
        "SET_OPERATOR_NOVELTY",
    }
)
_TOP_LEVEL_KEYS = frozenset(
    {"mutation_type", "target", "old_value", "new_value", "reason"}
)
_IDENTITY_KEYS = frozenset(
    {
        "program_id",
        "parent_program_id",
        "version",
        "origin",
        "lineage_id",
        "iteration_id",
        "timestamp",
        "run_id",
        "parent_program",
        "program",
    }
)


def materialize_v1_typed_candidate(
    parent_code: str,
    patch_text: str,
    system_child_id: str,
) -> str:
    """Apply one semantic patch and assign all identity fields in trusted code."""
    dispatched = _regenerate_dispatch("materialize_v1_typed_candidate")
    if dispatched is not None:
        return dispatched(parent_code, patch_text, system_child_id)
    parent = parse_v1_genome(parent_code).program
    patch = parse_v1_typed_patch(patch_text)
    child = _apply_patch(parent, patch)
    if child.target != parent.target:
        raise ValueError("TARGET is frozen; SINGLE and target drift are forbidden")
    if tuple(operator.op for operator in child.edit.operators) != ("REGENERATE",):
        raise ValueError("compact experiment permits REGENERATE only")
    child = replace(
        child,
        program_id="oe_" + re.sub(r"[^A-Za-z0-9]", "", system_child_id),
        version=parent.version + 1,
        parent_program_id=parent.program_id,
        origin="OpenEvolve",
    )
    validate_v1_lineage(parent, child)
    return serialize_v1_genome(child, parent)


def parse_v1_typed_patch(
    text: str, parent_code: str | None = None
) -> Mapping[str, Any]:
    dispatched = _regenerate_dispatch("parse_v1_typed_patch")
    if dispatched is not None:
        return dispatched(text, parent_code)
    row = _extract_json(text)
    forbidden = sorted(_find_forbidden_identity_keys(row))
    if forbidden:
        raise ValueError(f"identity/lineage fields are system-managed: {forbidden}")
    required = {"mutation_type", "target", "old_value", "new_value"}
    missing = required - set(row)
    if missing:
        raise ValueError(f"typed patch is missing required fields: {sorted(missing)}")
    unexpected = set(row) - _TOP_LEVEL_KEYS
    if unexpected:
        raise ValueError(f"typed patch contains unsupported fields: {sorted(unexpected)}")
    mutation_type = str(row.get("mutation_type", ""))
    if mutation_type not in TYPED_MUTATIONS:
        raise ValueError(f"unsupported mutation_type: {mutation_type}")
    target = row.get("target", {})
    if not isinstance(target, Mapping):
        raise ValueError("typed patch target must be an object")
    return row


def v1_phenotype_fingerprint_from_code(code: str) -> str:
    dispatched = _regenerate_dispatch("v1_phenotype_fingerprint_from_code")
    if dispatched is not None:
        return dispatched(code)
    return v1_fingerprint(parse_v1_genome(code).program)


def _apply_patch(
    parent: WeaknessEditProgram,
    patch: Mapping[str, Any],
) -> WeaknessEditProgram:
    mutation_type = str(patch["mutation_type"])
    target = patch.get("target", {})
    assert isinstance(target, Mapping)
    old_value = patch.get("old_value")
    new_value = patch.get("new_value")
    child = parent

    if mutation_type == "SET_TARGET":
        _require_empty_target(target)
        current = {
            "weakness_ids": list(parent.target.weakness_ids),
            "logic": parent.target.logic,
        }
        _require_old(old_value, current)
        if not isinstance(new_value, Mapping):
            raise ValueError("SET_TARGET new_value must be an object")
        weakness_ids = tuple(str(value) for value in new_value.get("weakness_ids", ()))
        logic = "SINGLE" if len(weakness_ids) == 1 else "AND"
        supplied_logic = str(new_value.get("logic", logic)).upper()
        if supplied_logic != logic:
            raise ValueError("SET_TARGET logic does not match weakness count")
        child = replace(parent, target=V1Target(weakness_ids, logic))
    elif mutation_type == "ADD_OPERATOR":
        index = _operator_index(target, allow_end=True, length=len(parent.edit.operators))
        if old_value is not None:
            raise ValueError("ADD_OPERATOR old_value must be null")
        operators = list(parent.edit.operators)
        operators.insert(index, _parse_operator(new_value))
        child = replace(parent, edit=replace(parent.edit, depth=len(operators), operators=tuple(operators)))
    elif mutation_type == "DELETE_OPERATOR":
        index = _operator_index(target, length=len(parent.edit.operators))
        _require_old(old_value, _operator_dict(parent.edit.operators[index]))
        if new_value is not None:
            raise ValueError("DELETE_OPERATOR new_value must be null")
        operators = list(parent.edit.operators)
        operators.pop(index)
        child = replace(parent, edit=replace(parent.edit, depth=len(operators), operators=tuple(operators)))
    elif mutation_type == "REPLACE_OPERATOR":
        index = _operator_index(target, length=len(parent.edit.operators))
        _require_old(old_value, _operator_dict(parent.edit.operators[index]))
        operators = list(parent.edit.operators)
        operators[index] = _parse_operator(new_value)
        child = replace(parent, edit=replace(parent.edit, operators=tuple(operators)))
    elif mutation_type == "SWAP_OPERATOR_ORDER":
        _require_exact_keys(target, {"left_index", "right_index"})
        left, right = int(target["left_index"]), int(target["right_index"])
        if left == right or min(left, right) < 0 or max(left, right) >= len(parent.edit.operators):
            raise ValueError("invalid SWAP_OPERATOR_ORDER indices")
        current = [_operator_dict(value) for value in parent.edit.operators]
        _require_old(old_value, current)
        operators = list(parent.edit.operators)
        operators[left], operators[right] = operators[right], operators[left]
        expected_new = [_operator_dict(value) for value in operators]
        if new_value is not None and _canonical(new_value) != _canonical(expected_new):
            raise ValueError("SWAP_OPERATOR_ORDER new_value does not match requested swap")
        child = replace(parent, edit=replace(parent.edit, operators=tuple(operators)))
    else:
        index = _operator_index(target, length=len(parent.edit.operators))
        operator = parent.edit.operators[index]
        if mutation_type == "SET_OPERATOR_MODE":
            _require_old(old_value, operator.mode)
            changed = replace(operator, mode=str(new_value))
        elif mutation_type == "SET_OPERATOR_STRENGTH":
            _require_old(old_value, operator.strength)
            changed = replace(operator, strength=int(new_value))
        else:
            _require_old(old_value, operator.novelty)
            changed = replace(
                operator,
                novelty=str(new_value) if new_value is not None else None,
            )
        operators = list(parent.edit.operators)
        operators[index] = changed
        child = replace(parent, edit=replace(parent.edit, operators=tuple(operators)))

    if child.is_regenerate != parent.is_regenerate:
        generate_defaults, constraint, validate = branch_defaults(child.is_regenerate)
        child = replace(
            child,
            generate=replace(
                generate_defaults,
                variants_per_sample=child.generate.variants_per_sample,
            ),
            constraint=constraint,
            validate=validate,
        )
    return child


def _parse_operator(value: Any) -> V1Operator:
    if not isinstance(value, Mapping):
        raise ValueError("operator value must be an object")
    _require_exact_keys(value, {"op", "mode", "strength", "novelty"}, optional={"novelty"})
    return V1Operator(
        op=str(value["op"]),
        mode=str(value["mode"]),
        strength=int(value["strength"]),
        novelty=str(value["novelty"]) if value.get("novelty") is not None else None,
    )


def _operator_index(target: Mapping[str, Any], *, length: int, allow_end: bool = False) -> int:
    _require_exact_keys(target, {"operator_index"})
    index = int(target["operator_index"])
    upper = length if allow_end else length - 1
    if index < 0 or index > upper:
        raise ValueError(f"operator_index out of range: {index}")
    return index


def _operator_dict(operator: V1Operator) -> dict[str, Any]:
    return asdict(operator)


def _require_old(actual: Any, expected: Any) -> None:
    if _canonical(actual) != _canonical(expected):
        raise ValueError(f"typed patch old_value mismatch: expected {expected!r}, got {actual!r}")


def _require_empty_target(target: Mapping[str, Any]) -> None:
    _require_exact_keys(target, set())


def _require_exact_keys(
    value: Mapping[str, Any], required: set[str], *, optional: set[str] | None = None
) -> None:
    optional = optional or set()
    keys = set(value)
    if not required <= keys or not keys <= required | optional:
        raise ValueError(
            f"invalid keys: required={sorted(required)}, optional={sorted(optional)}, got={sorted(keys)}"
        )


def _find_forbidden_identity_keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key) in _IDENTITY_KEYS:
                found.add(str(key))
            found.update(_find_forbidden_identity_keys(child))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for child in value:
            found.update(_find_forbidden_identity_keys(child))
    return found


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _extract_json(text: str) -> Mapping[str, Any]:
    value = text.strip()
    candidates = [
        match.group(1).strip()
        for match in re.finditer(r"```(?:json)?\s*(.*?)```", value, re.S | re.I)
    ]
    candidates.append(value)
    decoder = json.JSONDecoder()
    mappings: list[Mapping[str, Any]] = []
    for candidate in candidates:
        try:
            decoded = json.loads(candidate)
            if isinstance(decoded, Mapping):
                mappings.append(decoded)
        except json.JSONDecodeError:
            pass
        # Decode every complete JSON object independently.  This handles API
        # responses containing prose/reasoning or more than one example object
        # without joining the first opening brace to the final closing brace.
        for index, char in enumerate(candidate):
            if char != "{":
                continue
            try:
                decoded, _end = decoder.raw_decode(candidate[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(decoded, Mapping):
                mappings.append(decoded)
    # Some reasoning models wrap the requested patch in ``patch``/``result``
    # or encode it as a JSON string value. Walk every decoded response instead
    # of accepting the outer protocol object as the candidate patch.
    expanded: list[Mapping[str, Any]] = []
    for row in mappings:
        expanded.extend(_nested_mappings(row))
    required = {"mutation_type", "target", "old_value", "new_value"}
    for row in reversed(expanded):
        if required <= set(row):
            return row
    if expanded:
        return expanded[-1]
    raise ValueError("typed patch contains no JSON object") from None


def _nested_mappings(value: Any) -> list[Mapping[str, Any]]:
    rows: list[Mapping[str, Any]] = []
    if isinstance(value, Mapping):
        rows.append(value)
        for child in value.values():
            rows.extend(_nested_mappings(child))
        return rows
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for child in value:
            rows.extend(_nested_mappings(child))
        return rows
    if isinstance(value, str) and "{" in value:
        decoder = json.JSONDecoder()
        for index, char in enumerate(value):
            if char != "{":
                continue
            try:
                decoded, _end = decoder.raw_decode(value[index:])
            except json.JSONDecodeError:
                continue
            rows.extend(_nested_mappings(decoded))
    return rows
