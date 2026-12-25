import re

from Aevolve.core.io import stable_hash as canonical_hash

from .scalar import scalar_latex


def grade_raw(task):
    from .answers import extract_final_answer
    from .equivalence import equivalent
    from .symbolic import repetition_8gram

    row, raw = task
    body = raw["response"]
    choice = body["choices"][0]
    text = choice["message"].get("content") or ""
    answer = extract_final_answer(text)
    eq = None
    if answer.status == "OK":
        import re

        def strip(x):
            return re.sub(r"\s+", "", str(x)).strip("$")

        eq = (
            True
            if strip(answer.value) == strip(row["expected_answer"])
            else equivalent(answer.value, row["expected_answer"])
        )
    status = (
        "UNPARSED"
        if answer.status != "OK"
        else "UNCERTAIN"
        if eq is None
        else "CORRECT"
        if eq
        else "INCORRECT"
    )
    return dict(
        question_id=row["question_id"],
        problem_id=row["problem_id"],
        expected_answer=row["expected_answer"],
        predicted_answer=answer.value,
        correct=int(eq is True),
        judge_status=status,
        extraction=answer.audit(),
        finish_reason=choice["finish_reason"],
        completed=choice["finish_reason"] == "stop",
        output_tokens=body.get("usage", {}).get("completion_tokens", 0),
        repetition_8gram=repetition_8gram(text),
        raw_response_sha256=canonical_hash(raw),
        domain=row.get("domain"),
        difficulty=row.get("difficulty"),
    )


def needs_semantic_judge(answer):
    # Detect prose rather than allowing a math parser to silently extract just
    # one tuple from e.g. "all six permutations of(-1,1,3)".
    if re.search(r"\bzeta\b", str(answer)):
        return True
    text = re.sub(r"\\[A-Za-z]+", " ", str(answer))
    names = set(re.findall(r"[A-Za-z]{3,}", text))
    return bool(
        names
        - {
            "sqrt",
            "log",
            "log10",
            "ln",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "exp",
            "zeta",
            "Rational",
            "frac",
            "arccos",
            "arcsin",
            "arctan",
        }
    )


def grade_response(row, response):
    raw = dict(
        response=dict(
            choices=[dict(message=dict(content=response["text"]), finish_reason=response["finish_reason"])],
            usage=response.get("usage", {}),
        ),
        request_hash=response["request_hash"],
    )
    normalized = dict(row, expected_answer=scalar_latex(row["expected_answer"]))
    value = grade_raw((normalized, raw))
    value["expected_answer"] = row["expected_answer"]
    if value["predicted_answer"]:
        from .symbolic import grade

        _, eq, _ = grade(
            "\\boxed{" + scalar_latex(value["predicted_answer"]) + "}", scalar_latex(row["expected_answer"])
        )
        if eq:
            value.update(correct=1, judge_status="CORRECT")
    value.update(
        requires_semantic_judge=needs_semantic_judge(row["expected_answer"]),
        grading_origin="FROZEN_SYMBOLIC_PLUS_SAFE_SCALAR",
        strict_correct=int(value["correct"] and value["completed"]),
    )
    value.update(
        cohort=row["cohort"],
        skill=row.get("skill"),
        family_id=row.get("family_id"),
        parent_id=row.get("parent_id"),
    )
    tokens = response["generated_token_ids"]
    value.update(generated_token_ids_sha256=canonical_hash(tokens), generated_token_count=len(tokens))
    return value
