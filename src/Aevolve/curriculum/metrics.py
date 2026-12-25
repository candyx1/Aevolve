"""Paired transfer estimates and signed training-feedback diagnostics."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any

Row = Mapping[str, Any]


def _fields(row: Row, keys: tuple[str, ...], where: str) -> None:
    if not isinstance(row, Mapping):
        raise ValueError(f"{where}: expected a mapping")
    for key in keys:
        if key not in row:
            raise ValueError(f"{where}: missing {key}")


def _name(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{where}: expected a nonempty, trimmed string")
    return value


def _integer(value: Any, where: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{where}: expected an integer >= {minimum}")
    return value


def _paired_grid(rows: Iterable[Row], arms: tuple[str, str]):
    counts = {}
    seeds = set()
    panels = defaultdict(dict)
    for i, row in enumerate(rows, 1):
        where = f"comparison row {i}"
        _fields(row, ("panel", "seed", "arm", "question_id", "passed", "total"), where)
        panel = _name(row["panel"], f"{where} panel")
        question = _name(row["question_id"], f"{where} question_id")
        seed = _integer(row["seed"], f"{where} seed")
        arm = _name(row["arm"], f"{where} arm")
        if arm not in arms:
            raise ValueError(f"{where}: unexpected arm {arm!r}")
        total = _integer(row["total"], f"{where} total", 1)
        passed = _integer(row["passed"], f"{where} passed")
        key = panel, seed, arm, question
        if key in counts:
            raise ValueError(f"{where}: duplicate result for {key}")
        if passed > total:
            raise ValueError(f"{where}: passed exceeds total")
        if panels[panel].setdefault(question, total) != total:
            raise ValueError(f"{where}: inconsistent total for {(panel, question)}")
        counts[key] = passed
        seeds.add(seed)
    if not counts:
        raise ValueError("Empty comparison")
    seeds = sorted(seeds)
    for panel, questions in panels.items():
        for question in questions:
            for seed in seeds:
                for arm in arms:
                    key = panel, seed, arm, question
                    if key not in counts:
                        raise ValueError(f"Missing result for {key}")
    return counts, panels, seeds


def _statistics(np, estimates, samples, outcomes, seeds):
    bounds = np.quantile(samples, [0.025, 0.975], axis=0)

    def describe(i):
        treated, reference, gain = estimates[i]
        return {
            "treatment_pct": float(treated),
            "baseline_pct": float(reference),
            "pp": float(gain),
            "question_ci95": bounds[:, i].tolist(),
            "win_tie_loss": outcomes[i].tolist(),
        }

    return {"per_seed": {str(s): describe(i) for i, s in enumerate(seeds)}, "pooled": describe(-1)}


def compare(rows: Iterable[Row], *, treatment="structure", baseline="difficulty", draws=5000, seed=0) -> dict:
    """Equally weight panels, questions within each panel, and fixed paired seeds.

    Bootstrap questions independently per panel. Reuse the same question draw
    for both arms and every training seed, including the pooled estimate.
    """
    arms = (_name(treatment, "treatment"), _name(baseline, "baseline"))
    if treatment == baseline:
        raise ValueError("Treatment and baseline must differ")
    _integer(draws, "draws", 1)
    _integer(seed, "seed")
    counts, panels, seeds = _paired_grid(rows, arms)
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("compare() requires NumPy. Install the checks extra or NumPy.") from exc

    rng = np.random.default_rng(seed)
    output = {}
    n_columns = len(seeds) + 1
    overall = np.zeros((n_columns, 3))
    intervals = np.zeros((draws, n_columns))
    outcomes = np.zeros((n_columns, 3), dtype=np.int64)
    for panel, items in sorted(panels.items()):
        n = len(items)
        values = np.empty((n, n_columns, 3))
        for j, (question, k) in enumerate(sorted(items.items())):
            x = [counts[panel, s, treatment, question] for s in seeds]
            y = [counts[panel, s, baseline, question] for s in seeds]
            # Pool integer counts before dividing so opposing seed effects can tie exactly.
            for i, (a, b) in enumerate(zip([*x, sum(x)], [*y, sum(y)], strict=True)):
                denominator = k * len(seeds) if i == len(seeds) else k
                values[j, i] = 100 * (a / denominator), 100 * (b / denominator), 100 * ((a - b) / denominator)
        points = values.mean(axis=0)
        delta = values[:, :, 2]
        wins = np.stack([(delta > 0).sum(0), (delta == 0).sum(0), (delta < 0).sum(0)], axis=1)
        samples = np.empty_like(intervals)
        # Limit transient storage for the draw-by-question-by-seed tensor.
        batch = max(1, 1_000_000 // (n * n_columns))
        for lo in range(0, draws, batch):
            hi = min(draws, lo + batch)
            indices = rng.integers(0, n, size=(hi - lo, n), dtype=np.int32)
            samples[lo:hi] = delta[indices].mean(axis=1)
        output[panel] = {"questions": n, **_statistics(np, points, samples, wins, seeds)}
        overall += points
        intervals += samples
        outcomes += wins
    return {
        "treatment": treatment,
        "baseline": baseline,
        "draws": draws,
        "seed": seed,
        "training_seeds": seeds,
        "rows": len(counts),
        "panels": output,
        "overall": {
            "questions": sum(len(q) for q in panels.values()),
            **_statistics(np, overall / len(panels), intervals / len(panels), outcomes, seeds),
        },
    }


@dataclass(frozen=True)
class _Group:
    correct: int
    positive: int
    negative: int
    strict_draws: int

    @property
    def mixed(self):
        return bool(self.positive and self.negative)

    @property
    def strict(self):
        return self.mixed and bool(self.strict_draws)


def _group(samples, high, where):
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{where}: samples must be a nonempty list")
    wins = positive = negative = strict = 0
    for j, sample in enumerate(samples, 1):
        context = f"{where}, sample {j}"
        _fields(sample, ("advantage", "correct", "opposite_correct"), context)
        adv, own, opposite = (sample[k] for k in ("advantage", "correct", "opposite_correct"))
        if type(adv) not in (int, float) or (isinstance(adv, float) and not isfinite(adv)):
            raise ValueError(f"{context}: expected a finite numeric advantage")
        if type(own) is not bool or type(opposite) is not bool:
            raise ValueError(f"{context}: both correctness flags must be boolean")
        if (adv > 0 and not own) or (adv < 0 and own):
            raise ValueError(f"{context}: advantage sign contradicts training correctness")
        wins += own
        positive += adv > 0
        negative += adv < 0
        strict += high and adv < 0 and opposite
    if bool(positive) != bool(negative):
        raise ValueError(f"{where}: one-sided nonzero group advantages")
    return _Group(wins, positive, negative, strict)


def _rate(hits, n):
    return hits / n if n else None


def _feedback_counts(pairs, k):
    totals = Counter()
    ever_mixed, ever_strict = set(), set()
    sides_mixed = set()
    for pair_id, high, first, second in pairs:
        both_mixed = first.mixed and second.mixed
        if both_mixed:
            ever_mixed.add(pair_id)
        if first.strict and second.strict:
            ever_strict.add(pair_id)
        totals.update(
            pair_epochs=1,
            high_pair_epochs=int(high),
            both_mixed_same_epoch=int(both_mixed),
            both_zero_same_epoch=int(first.correct == second.correct == 0),
            both_strict_same_epoch=int(first.strict and second.strict),
        )
        for side, group in enumerate((first, second)):
            if group.mixed:
                sides_mixed.add((pair_id, side))
            totals.update(
                correct=group.correct,
                mixed_groups=int(group.mixed),
                all_zero_groups=int(group.correct == 0),
                positive=group.positive,
                negative=group.negative,
                high_groups=int(high),
                high_mixed_groups=int(high and group.mixed),
                other_full=group.strict_draws,
                with_other_full=int(group.strict),
            )
    n = totals["pair_epochs"]
    high_n, strict = totals["high_groups"], totals["with_other_full"]
    return {
        "pair_epochs": n,
        "item_groups": 2 * n,
        "responses": 2 * n * k,
        "correct": totals["correct"],
        "train_correct_rate": _rate(totals["correct"], 2 * n * k),
        "positive": totals["positive"],
        "negative": totals["negative"],
        "zero_advantage": 2 * n * k - totals["positive"] - totals["negative"],
        "all_zero_groups": totals["all_zero_groups"],
        "mixed_groups": totals["mixed_groups"],
        "mixed_group_rate": _rate(totals["mixed_groups"], 2 * n),
        "both_zero_same_epoch": totals["both_zero_same_epoch"],
        "both_mixed_same_epoch": totals["both_mixed_same_epoch"],
        "both_mixed_same_epoch_rate": _rate(totals["both_mixed_same_epoch"], n),
        "both_sides_ever_mixed": sum(side == 0 and (q, 1) in sides_mixed for q, side in sides_mixed),
        "both_ever_mixed_same_epoch": len(ever_mixed),
        "direction_defined": bool(high_n),
        "high_groups": high_n,
        "high_mixed_groups": totals["high_mixed_groups"],
        "other_full": totals["other_full"],
        "with_other_full": strict,
        "strict_rate_high": _rate(strict, high_n),
        "strict_rate_mixed": _rate(strict, totals["high_mixed_groups"]),
        "both_strict_same_epoch": totals["both_strict_same_epoch"],
        "both_strict_same_epoch_rate": _rate(totals["both_strict_same_epoch"], totals["high_pair_epochs"]),
        "high_pair_epochs": totals["high_pair_epochs"],
        "both_ever_strict_same_epoch": len(ever_strict),
    }


def feedback(rows: Iterable[Row]) -> dict:
    """Read signed training groups, counting each High side at most once per epoch."""
    pairs = defaultdict(dict)
    levels = {}
    k = None
    for i, row in enumerate(rows, 1):
        where = f"feedback row {i}"
        _fields(row, ("epoch", "pair_id", "side", "high", "samples"), where)
        epoch = _integer(row["epoch"], f"{where} epoch", 1)
        pair = _name(row["pair_id"], f"{where} pair_id")
        side = _integer(row["side"], f"{where} side")
        high = row["high"]
        if side not in (0, 1) or type(high) is not bool:
            raise ValueError(f"{where}: expected side 0 or 1 and a boolean high flag")
        if levels.setdefault(pair, high) != high:
            raise ValueError(f"{where}: inconsistent High/Low label for {pair!r}")
        sides = pairs[epoch, pair]
        if side in sides:
            raise ValueError(f"{where}: duplicate group for {(epoch, pair, side)}")
        sides[side] = _group(row["samples"], high, where)
        if k is None:
            k = len(row["samples"])
        if k != len(row["samples"]):
            raise ValueError(f"{where}: inconsistent sample count per group")
    if not pairs:
        raise ValueError("Empty feedback")
    by_epoch = defaultdict(list)
    by_level = {"high": [], "low": []}
    for (epoch, pair), sides in sorted(pairs.items()):
        if set(sides) != {0, 1}:
            raise ValueError(f"Missing side for {(epoch, pair)}")
        record = (pair, levels[pair], sides[0], sides[1])
        by_epoch[epoch].append(record)
        by_level["high" if levels[pair] else "low"].append(record)
    return {
        **_feedback_counts((r for records in by_epoch.values() for r in records), k),
        "group_size": k,
        "epochs": len(by_epoch),
        "unique_pairs": len(levels),
        "by_epoch": {str(epoch): _feedback_counts(records, k) for epoch, records in by_epoch.items()},
        "by_level": {lvl: _feedback_counts(records, k) for lvl, records in by_level.items()},
    }
