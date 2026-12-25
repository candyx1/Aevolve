from collections import defaultdict

import numpy as np


def paired_bootstrap(arrays, questions, families, draws=20000):
    rng = np.random.default_rng(20261027)
    seed_weights = rng.multinomial(8, [1 / 8] * 8, size=draws)
    result = {key: {} for key in arrays}
    for cohort in ["math500", "omni600"]:
        groups = defaultdict(list)
        for i, q in enumerate(questions):
            if q["cohort"] == cohort:
                groups[families[q["question_id"]]].append(i)
        indexes = list(groups.values())
        sizes = np.array([len(g) for g in indexes])
        weights = rng.multinomial(len(indexes), [1 / len(indexes)] * len(indexes), size=draws).astype(float)
        denominator = (weights @ sizes) * 8
        for label, a in arrays.items():
            sums = np.stack([a[g].sum(0) for g in indexes])
            result[label][cohort] = ((weights @ sums) * seed_weights).sum(1) / denominator
    for label in arrays:
        result[label]["ALL"] = (500 * result[label]["math500"] + 600 * result[label]["omni600"]) / 1100
    return result
