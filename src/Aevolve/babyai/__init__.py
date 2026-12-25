"""Matched BabyAI curricula and closed-loop position-swap evaluation.

Optional MiniGrid, Torch and Transformers imports only occur when requested.
"""

from .core import (
    ACTIONS,
    CONDITIONS,
    SWAP_TASKS,
    TASKS,
    Action,
    Ineligible,
    Layout,
    Observation,
    Policy,
    load_panel,
    save_panel,
)
from .course import Course, Decision, Practice, build_pool, materialize, select_course
from .native import Episode, start
from .panel import build_panel
from .planner import Route, teacher
from .policy import action_loss, action_prompt, qwen_policy, tiny_policy, train_course
from .rollout import (
    Result,
    UniformPolicy,
    compare_arms,
    evaluate,
    evaluate_pairs,
    paired_summary,
    parent_wins,
    replay,
)

__all__ = [
    "ACTIONS",
    "CONDITIONS",
    "SWAP_TASKS",
    "TASKS",
    "Action",
    "Ineligible",
    "Layout",
    "Observation",
    "Policy",
    "load_panel",
    "save_panel",
    "Course",
    "Decision",
    "Practice",
    "build_pool",
    "materialize",
    "select_course",
    "Episode",
    "start",
    "build_panel",
    "Route",
    "teacher",
    "action_loss",
    "action_prompt",
    "qwen_policy",
    "tiny_policy",
    "train_course",
    "Result",
    "UniformPolicy",
    "compare_arms",
    "evaluate",
    "evaluate_pairs",
    "paired_summary",
    "parent_wins",
    "replay",
]
