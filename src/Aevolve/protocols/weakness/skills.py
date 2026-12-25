"""Minimal-necessary labels and overlapping fixed-leaf diagnostics."""


def validate_labels(questions, tree, labels):
    leaves = tree["leaves"]
    if len(leaves) != len(set(leaves)) or any(s not in tree["nodes"] for s in leaves):
        raise ValueError("Invalid fixed leaf IDs")
    lookup = {r["question_id"]: r for r in labels}
    if len(lookup) != len(labels) or set(lookup) != {q["question_id"] for q in questions}:
        raise ValueError("Attribution must bind each question exactly once")
    for row in labels:
        ids = row["required_leaf_skill_ids"]
        if not isinstance(ids, list) or len(ids) != len(set(ids)) or set(ids) - set(leaves):
            raise ValueError("Duplicate or invented leaf label")
    return lookup


def leaf_comparison(
    questions, tree, labels, arms, *, reference="E5", min_questions=20, maximum_accuracy=0.30
):
    labels = validate_labels(questions, tree, labels)
    ids = {q["question_id"] for q in questions}
    if reference not in arms or any(set(rates) != ids for rates in arms.values()):
        raise ValueError("All models must cover the identical question universe")
    rows = []
    for skill in tree["leaves"]:
        members = sorted(q for q in ids if skill in labels[q]["required_leaf_skill_ids"])
        values = {
            name: sum(rates[q] for q in members) / len(members) if members else None
            for name, rates in arms.items()
        }
        rows.append(
            dict(
                skill_id=skill,
                path=tree["nodes"][skill]["path"],
                n_questions=len(members),
                accuracies=values,
                delta_pp={
                    name: 100 * (value - values[reference]) if members else None
                    for name, value in values.items()
                },
                weakness_review_candidate=bool(
                    len(members) >= min_questions and values[reference] <= maximum_accuracy
                ),
                interpretation="Overlapping model-assisted skill subsets; eligibility is not an automatic training decision",
            )
        )
    return rows
