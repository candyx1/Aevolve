from __future__ import annotations

from .regenerate_schema import (
    AnchorConfig,
    AnchorPolicy,
    AnswerSpaceConfig,
    AnswerType,
    Band,
    Constructor,
    ConstructorType,
    GeneratorProgram,
    NoveltyConfig,
    OutputConfig,
    ReasoningConfig,
    RepresentationConfig,
    RepresentationMode,
    SynthesisConfig,
)


def compile_joint_seeds(
    *, attempts: int = 16, correct_count: int = 2, incorrect_count: int = 2
) -> tuple[GeneratorProgram, ...]:
    common = {
        "schema_version": 1,
        "answer_space": AnswerSpaceConfig(
            allowed_types=(
                AnswerType.INTEGER,
                AnswerType.RATIONAL,
                AnswerType.EXACT_REAL_EXPRESSION,
                AnswerType.FINITE_SET,
            )
        ),
        "output": OutputConfig(
            attempted_candidates=attempts, require_complete_solution=True
        ),
    }
    specs = (
        (
            AnchorPolicy.CLUSTER_REPRESENTATIVE,
            (Constructor(type=ConstructorType.COMPOSE, mode="serial_dependency"),),
            RepresentationMode.SYMBOLIC,
            Band.MEDIUM,
            Band.MEDIUM,
        ),
        (
            AnchorPolicy.CLUSTER_REPRESENTATIVE,
            (Constructor(type=ConstructorType.COMPOSE, mode="joint_dependency"),),
            RepresentationMode.MIXED,
            Band.MEDIUM,
            Band.MEDIUM,
        ),
        (
            AnchorPolicy.CLUSTER_REPRESENTATIVE,
            (
                Constructor(type=ConstructorType.BRIDGE, mode="mastered_to_weakness"),
                Constructor(type=ConstructorType.COMPOSE, mode="serial_dependency"),
            ),
            RepresentationMode.MIXED,
            Band.HIGH,
            Band.MEDIUM,
        ),
        (
            AnchorPolicy.CLUSTER_REPRESENTATIVE,
            (
                Constructor(type=ConstructorType.REFRAME, mode="new_representation"),
                Constructor(type=ConstructorType.COMPOSE, mode="joint_dependency"),
            ),
            RepresentationMode.VERBAL,
            Band.MEDIUM,
            Band.HIGH,
        ),
    )
    return tuple(
        GeneratorProgram(
            anchor=AnchorConfig(
                policy=policy,
                correct_count=correct_count,
                incorrect_count=incorrect_count,
                diversity_policy="cluster_balanced",
            ),
            synthesis=SynthesisConfig(constructors=constructors),
            representation=RepresentationConfig(mode=representation),
            reasoning=ReasoningConfig(
                depth_band=depth, max_new_macro_dependencies=1
            ),
            novelty=NoveltyConfig(band=novelty, require_new_structure=True),
            **common,
        )
        for policy, constructors, representation, depth, novelty in specs
    )


def compile_v3_reliability_seeds(
    *, attempts: int = 16, correct_count: int = 2, incorrect_count: int = 2
) -> tuple[GeneratorProgram, ...]:
    """Compile the three explicit V3 dependency hypotheses for one A+B lineage.

    A+B remains an unordered capability set.  Direction lives in the COMPOSE
    mode and is never inferred from lexical skill-id order.
    """

    common = {
        "schema_version": 1,
        "anchor": AnchorConfig(
            policy=AnchorPolicy.CLUSTER_REPRESENTATIVE,
            correct_count=correct_count,
            incorrect_count=incorrect_count,
            diversity_policy="cluster_balanced",
        ),
        "representation": RepresentationConfig(mode=RepresentationMode.MIXED),
        "reasoning": ReasoningConfig(
            depth_band=Band.MEDIUM,
            max_new_macro_dependencies=1,
        ),
        "novelty": NoveltyConfig(
            band=Band.MEDIUM,
            require_new_structure=True,
        ),
        "answer_space": AnswerSpaceConfig(
            allowed_types=(AnswerType.INTEGER, AnswerType.RATIONAL)
        ),
        # In V3 the complete solution is supplied by solver A, not the editor.
        "output": OutputConfig(
            attempted_candidates=attempts,
            require_complete_solution=True,
        ),
    }
    return tuple(
        GeneratorProgram(
            synthesis=SynthesisConfig(
                constructors=(
                    Constructor(type=ConstructorType.COMPOSE, mode=hypothesis),
                )
            ),
            **common,
        )
        for hypothesis in ("A_TO_B", "B_TO_A", "JOINT")
    )
