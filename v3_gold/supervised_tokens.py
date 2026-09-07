"""Shared tokenization and response-mask boundary for HF and vLLM NLL."""


def supervision_tokens(tokenizer, row, max_length, strict=True):
    user = str(row["input"]) + "\nPlease reason step by step and put the final answer in \\boxed{}."
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template([{"role": "user", "content": user},
        {"role": "assistant", "content": str(row["output"])}], tokenize=False, add_generation_prompt=False)
    ids = tokenizer(full, add_special_tokens=False).input_ids
    prefix = len(tokenizer(prompt, add_special_tokens=False).input_ids)
    if strict:
        if len(ids) > max_length:
            raise ValueError(f"supervision_too_long:{len(ids)}>{max_length}; refusing label truncation")
        if len(ids) <= prefix or len(ids) < 2:
            raise ValueError("empty_response_loss_mask")
    return ids[:max_length], min(prefix, max_length)
