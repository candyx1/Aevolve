from collections import Counter

from .answers import extract_final_answer


def grade(response: str, answer: str) -> tuple[str, bool, dict]:
    """Use the project's stable symbolic grader with LIMO's boxed convention."""
    from math_verify import parse, verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    extraction = [LatexExtractionConfig(), ExprExtractionConfig()]
    final = extract_final_answer(response)
    gold = parse("$" + str(answer) + "$", extraction_config=extraction)
    prediction = parse("$" + final.value + "$", extraction_config=extraction) if final.status == "OK" else []
    return final.value, bool(gold and prediction and verify(gold, prediction)), final.audit()


def repetition_8gram(text: str) -> float:
    tokens = text.split()
    grams = [tuple(tokens[i : i + 8]) for i in range(max(0, len(tokens) - 7))]
    if not grams:
        return 0.0
    counts = Counter(grams)
    return sum(value - 1 for value in counts.values()) / len(grams)
