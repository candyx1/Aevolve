from __future__ import annotations

import hashlib
import json
from types import MappingProxyType
from typing import Mapping

from .v1_schema import PRIMITIVE_MODES


_RAW_STRENGTH_INSTRUCTIONS: dict[str, dict[str, tuple[str, str, str]]] = {
    "REPHRASE": {
        "lexical": (
            "Rewrite only 1-3 non-critical words or short phrases with contextually equivalent wording. Do not change notation, sentence organization, logical relations, entities, quantities, conditions, or reasoning.",
            "Paraphrase wording and sentence syntax across the problem while preserving all mathematical content exactly. Do not change notation, mathematical relations, problem structure, or the required reasoning path.",
            "Rewrite the full statement in substantially different natural language while preserving every symbol, quantity, relation, assumption, task structure, and necessary reasoning step exactly.",
        ),
        "symbolic": (
            "Replace exactly one local expression or notation with a mathematically equivalent symbolic form. Do not alter structure or reasoning requirements.",
            "Rewrite several related expressions with one consistent equivalent notation or algebraic representation while preserving every semantic relation and the solution path.",
            "Re-express most mathematical content with a globally consistent alternative symbolic representation. Add no constraints, dependencies, or reasoning steps.",
        ),
        "structural": (
            "Reorder exactly one local sentence or condition without changing its logical role or dependencies.",
            "Reorganize multiple conditions or clauses into a different equivalent statement structure while preserving all dependencies and the original reasoning path.",
            "Reconstruct the full presentation order, condition ordering, and sentence grouping while preserving exact mathematical equivalence and the same necessary reasoning structure.",
        ),
    },
    "ADD_CONSTRAINT": {
        "range": (
            "Add exactly one relevant, mathematically valid range restriction to an existing variable; it must not fundamentally change the solution structure.",
            "Add exactly one range restriction that must be used to eliminate cases, choose a branch, or determine admissibility and that interacts with an existing condition.",
            "Add either two related range restrictions or one strong range condition that creates candidate branches requiring explicit admissibility reasoning. Keep the problem consistent and non-trivial.",
        ),
        "relation": (
            "Add exactly one simple, valid auxiliary relation between existing quantities that is relevant but requires minimal extra reasoning.",
            "Add exactly one non-trivial relation that interacts with an original condition and is necessary in the solution.",
            "Add two coupled relations, or one relation linking multiple existing quantities, to create a stronger consistent dependency system.",
        ),
        "boundary": (
            "Add exactly one simple, compatible boundary or endpoint condition.",
            "Add exactly one boundary condition that removes an otherwise valid family of cases and must be checked during solving.",
            "Add multiple compatible boundary conditions, or one boundary condition that interacts with several existing constraints.",
        ),
        "integrality": (
            "Require exactly one relevant quantity to be an integer while preserving a valid non-trivial problem.",
            "Add exactly one integrality or divisibility condition that must restrict candidate solutions.",
            "Add multiple related discrete constraints, such as integrality plus compatible divisibility or parity, requiring explicit discrete-case reasoning.",
        ),
        "auxiliary": (
            "Add exactly one simple auxiliary condition consistent with the task that supplies one usable piece of information.",
            "Add exactly one auxiliary condition that interacts with an existing relation and becomes necessary for solving the transformed problem.",
            "Add a small set of mutually related auxiliary conditions that jointly constrain the solution without introducing an unrelated topic.",
        ),
    },
    "DEEPEN_REASONING": {
        "hide_intermediate": (
            "Remove exactly one explicitly supplied intermediate result so it must be recovered with one additional inference. Preserve all information required for solvability.",
            "Remove exactly one important intermediate result that must be reconstructed from at least two existing pieces of information.",
            "Remove multiple related intermediate results so the solver must reconstruct a chain of at least two necessary inferences before the original main step.",
        ),
        "add_dependency": (
            "Introduce exactly one additional necessary dependency requiring one extra inference between the given information and final solution.",
            "Introduce one explicit necessary dependency that must be resolved before the original key step; the original direct shortcut must no longer suffice.",
            "Create a chain of at least two additional necessary dependencies, each feeding the next and both required for the final answer.",
        ),
        "multi_step": (
            "Transform exactly one direct inference into two explicit necessary steps.",
            "Require at least one additional intermediate computation or deduction before the original solution step, producing a clearly longer necessary reasoning chain.",
            "Require multiple sequential stages with at least two newly introduced intermediate deductions; add no decorative arithmetic or irrelevant steps.",
        ),
        "remove_shortcut": (
            "Remove exactly one explicit hint or obvious shortcut while preserving a straightforward alternative derivation.",
            "Make the original direct shortcut unavailable so an alternative necessary path based on the existing mathematical structure must be used.",
            "Block the dominant direct shortcut and closely equivalent immediate shortcuts, requiring a multi-step alternative route within the same mathematical topic.",
        ),
    },
    "COMPLICATE_INPUT": {
        "reorder": (
            "Reorder only one or two conditions locally while keeping related information easy to identify.",
            "Reorder the major conditions so logically related information is no longer consecutive, without adding dependencies.",
            "Substantially reorganize the full information order and interleave related conditions while preserving exact semantics and all original reasoning requirements.",
        ),
        "distribute_information": (
            "Split exactly one compound condition across two locations in the statement.",
            "Distribute several related pieces of information across different parts of the statement so they must be explicitly integrated.",
            "Distribute multiple mutually relevant conditions throughout the statement so parsing requires assembling information from several separated locations.",
        ),
        "multi_entity": (
            "Introduce exactly one additional relevant entity with a simple, clearly distinguishable role.",
            "Introduce multiple related entities that must be tracked separately and compared or connected.",
            "Introduce several interacting entities with distinct roles and relations while preserving the original mathematical core, topic, and solvability.",
        ),
        "contextualize": (
            "Wrap the mathematical task in one minimal realistic or abstract context without changing its reasoning.",
            "Embed the task in a richer context with multiple relevant quantities that must be mapped to the original mathematical variables.",
            "Use a substantially richer representation with multiple relevant objects and relations requiring non-trivial extraction of the unchanged mathematical structure; add no narrative noise.",
        ),
        "add_relevant_context": (
            "Add exactly one short piece of relevant background information.",
            "Add multiple relevant contextual facts, at least one of which must be integrated with the original conditions.",
            "Add a compact, information-dense context containing several relevant facts that must be jointly parsed without changing the core mathematical reasoning.",
        ),
    },
    "BACKWARD_REASON": {
        "inverse": (
            "Invert exactly one direct input-output relation: provide the original outcome and ask for one original input quantity.",
            "Create an inverse problem in which the original result is given and at least one intermediate relation must be reversed to recover the unknown.",
            "Create a multi-stage inverse problem requiring several linked reasoning steps to be reversed before the original unknown can be recovered.",
        ),
        "missing_condition": (
            "Remove exactly one simple condition and ask for its recovery from the final outcome.",
            "Remove exactly one non-trivial condition whose recovery requires combining the outcome with multiple remaining conditions.",
            "Remove multiple related pieces of information, or one structurally important condition, requiring multi-step reconstruction of the missing constraint.",
        ),
        "recover_parameter": (
            "Turn exactly one known parameter into the unknown and provide enough output information for direct recovery.",
            "Ask for a hidden parameter that must be inferred through at least one intermediate mathematical relation.",
            "Require parameter recovery through several linked constraints or candidate branches with explicit consistency checking.",
        ),
        "verify_candidate": (
            "Provide exactly one candidate and ask whether it satisfies the original conditions.",
            "Provide multiple plausible candidates and require verification against several original constraints.",
            "Provide several carefully constructed candidates that each satisfy only some conditions, requiring systematic elimination and consistency checking.",
        ),
    },
    "REGENERATE": {
        "bridge": (
            "Generate a new problem bridging a mastered neighboring skill to the target weakness.",
            "Generate a new boundary problem whose solution crosses from a neighboring skill into the target weakness.",
            "Generate a new problem with several linked steps forming a strict bridge into the target weakness.",
        ),
        "compose_serial": (
            "Generate a new problem using both target capabilities in a short serial dependency.",
            "Generate a new problem where the first target capability is required before the second can be used.",
            "Generate a new problem with a deep, unavoidable serial dependency between both target capabilities.",
        ),
        "compose_joint": (
            "Generate a new problem requiring both target capabilities in one key step.",
            "Generate a new problem where neither target capability can solve the key step alone.",
            "Generate a new problem with multiple linked steps that repeatedly require their joint use.",
        ),
        "invert": (
            "Generate a simple new inverse-direction problem for the target weakness.",
            "Generate a new inverse problem with partial information that requires reconstructing a hidden quantity.",
            "Generate a multi-stage inverse problem whose reconstruction centrally requires the target weakness.",
        ),
        "reframe": (
            "Generate a new problem expressing the target weakness in a different representation.",
            "Generate a new mixed-representation problem requiring conversion before applying the target weakness.",
            "Generate a structurally novel mixed-representation problem with several necessary conversions.",
        ),
        "novel_instance": (
            "Generate a new numerical and structural instance, not a paraphrase of the anchor.",
            "Generate a substantially new instance with one additional meaningful dependency.",
            "Generate a highly novel but verifiable instance with multiple linked dependencies.",
        ),
        "weakness_only": (
            "Generate a structurally simple new problem expressing the target weakness through exactly one clear, direct reasoning mechanism.",
            "Generate a new problem where the target weakness is necessary and interacts with at least one additional mathematical condition.",
            "Generate a new problem where the target weakness is central and realized through multiple linked dependencies or a strong compositional structure.",
        ),
        "weakness_plus_example": (
            "Use the reference only as a loose structural template and generate a simple new instance of the same target weakness.",
            "Use the reference as structural guidance but add one meaningful dependency or constraint interaction involving the target weakness.",
            "Create a substantially new problem inspired by the reference with a deeper, compositional realization of the same central weakness.",
        ),
        "weakness_plus_multiple_examples": (
            "Synthesize a new problem using one common pattern identified across the reference examples.",
            "Combine compatible structural elements from multiple examples into one coherent new problem where the target weakness is necessary.",
            "Integrate multiple compatible reference patterns into a stronger compositional instance that remains coherent and independently solvable.",
        ),
    },
}


OPERATOR_STRENGTH_INSTRUCTIONS: Mapping[
    str, Mapping[str, tuple[str, str, str]]
] = MappingProxyType(
    {
        operator: MappingProxyType(dict(modes))
        for operator, modes in _RAW_STRENGTH_INSTRUCTIONS.items()
    }
)


def compile_strength_instruction(op: str, mode: str, strength: int) -> str:
    """Compile an operator-specific discrete level into one fixed editor instruction."""
    try:
        instruction = OPERATOR_STRENGTH_INSTRUCTIONS[op][mode][strength - 1]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"unsupported operator/mode/strength: {op}/{mode}/{strength}") from exc
    if op == "REGENERATE":
        invariant = (
            " Preserve mathematical validity, the requested capabilities, domain, and "
            "answer contract, but do not preserve any anchor's concrete task. Apply only "
            "this operator family and add no unrelated topic."
        )
    else:
        invariant = (
            " Preserve mathematical validity and the core task. Apply only this operator "
            "family; do not use strength to cross into another operator's semantics or add "
            "unrelated topics."
        )
    return instruction + invariant


def strength_compiler_fingerprint() -> str:
    payload = json.dumps(
        _RAW_STRENGTH_INSTRUCTIONS,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _validate_compiler_coverage() -> None:
    expected = {(op, mode, level) for op, modes in PRIMITIVE_MODES.items() for mode in modes for level in (1, 2, 3)}
    actual = {
        (op, mode, level)
        for op, modes in OPERATOR_STRENGTH_INSTRUCTIONS.items()
        for mode, instructions in modes.items()
        for level in range(1, len(instructions) + 1)
    }
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(f"strength compiler coverage mismatch; missing={missing}, extra={extra}")


_validate_compiler_coverage()
