"""Canonical target-model messages shared by training and free generation."""

from __future__ import annotations

TARGET_MESSAGE_PROTOCOL = "qwen_math_messages_v2"
LEGACY_TRAIN_MESSAGE_PROTOCOL = "legacy_user_only_v1"
LIMO_MESSAGE_PROTOCOL = "limo_qwen_messages_v1"
TARGET_SYSTEM = "Solve the mathematical problem."
TARGET_PROMPT = "Please reason step by step and put the final answer in \\boxed{}."
LIMO_SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


def target_messages(problem: str, protocol: str = TARGET_MESSAGE_PROTOCOL) -> list[dict]:
    user = problem + "\n" + TARGET_PROMPT
    if protocol == TARGET_MESSAGE_PROTOCOL:
        return [{"role": "system", "content": TARGET_SYSTEM}, {"role": "user", "content": user}]
    if protocol == LEGACY_TRAIN_MESSAGE_PROTOCOL:
        return [{"role": "user", "content": user}]
    if protocol == LIMO_MESSAGE_PROTOCOL:
        return [{"role": "system", "content": LIMO_SYSTEM}, {"role": "user", "content": problem}]
    raise ValueError("Unknown target message protocol: " + str(protocol))


def target_prefix_ids(
    tokenizer, problem: str, protocol: str = TARGET_MESSAGE_PROTOCOL, chat_template_kwargs: dict | None = None
):
    return tokenizer.apply_chat_template(
        target_messages(problem, protocol),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
        **(chat_template_kwargs or {}),
    )
