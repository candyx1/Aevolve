"""Explicit, exact-checked reference for the frozen answer-only brick probe."""
import hashlib
from itertools import combinations

QUESTION_SHA256 = "1078149ab4690e53e61bc0b6904d4877b4658c4d20c967df111d50c09240f9a9"


def checked_brick_reference(problem: str, answer: str) -> tuple[str, dict]:
    if hashlib.sha256(problem.encode("utf-8")).hexdigest() != QUESTION_SHA256 or str(answer).strip() != "6":
        raise ValueError("unsupported answer-only probe; supply a verified full reference")
    patterns = list(combinations(range(8), 4))
    fitting = [a for a in patterns if all(x < y for x, y in zip(a, [b for b in range(8) if b not in a]))]
    if (len(patterns), len(fitting)) != (70, 14):
        raise ValueError("brick reference enumeration failed")
    solution = r"""Condition on the eight distinct sampled values, sorted in increasing order. Each choice of four positions for the a-values is equally likely, so there are C(8,4)=70 equally likely label patterns.
Sort the a-dimensions and b-dimensions separately. An axis-parallel fit after rotation exists exactly when a_(i)<b_(i) for i=1,2,3,4. Sufficiency follows by pairing sorted dimensions. For necessity, if a_(i)>b_(i), the 5-i dimensions a_(i),...,a_(4) could fit into at most 4-i of the b-dimensions, which is impossible.
In the combined increasing order, the sorted inequalities hold exactly when every prefix contains at least as many A labels as B labels. The reflection principle counts these balanced patterns as C(8,4)-C(8,3)=70-56=14. Equivalently, enumerate all 70 choices of four A positions and compare them componentwise to the four remaining B positions; exactly 14 satisfy the inequalities.
Thus p=14/70=1/5, independently of the eight sampled values. The requested sum of numerator and denominator is 1+5=\boxed{6}."""
    return solution, {"label_origin": "REGISTERED_EXACT_CHECKED_REFERENCE",
                      "checker": "BRICK_SORTED_MATCHING_ENUMERATION_V1",
                      "question_sha256": QUESTION_SHA256, "total_patterns": 70, "fitting_patterns": 14,
                      "original_reference_kind": "answer_only"}
