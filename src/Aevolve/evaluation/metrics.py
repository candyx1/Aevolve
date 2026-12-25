from collections import Counter

from .records import check_records, require


def benchmark_scores(rows, questions):
    check_records(rows, questions)
    totals = Counter()
    correct = Counter()
    for row in rows:
        totals[row["cohort"]] += 1
        correct[row["cohort"]] += row["correct"]
    require(totals == {"math500": 4000, "omni600": 4800}, "Wrong benchmark scope or sampling")
    result = {c: correct[c] / totals[c] for c in ("math500", "omni600")}
    result["ALL"] = (500 * result["math500"] + 600 * result["omni600"]) / 1100
    return result
