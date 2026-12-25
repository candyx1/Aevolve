"""R5 evaluator observations; never a fitness or generation field."""
from bisect import bisect_right
from dataclasses import dataclass
import math

from .contracts import stable_hash

METRIC_VERSION = "RESPONSE_MEAN_NLL_R5_V1"
COMPLETION_VERSION = "R5_MIN_6_VALID_OF_8_V1"
TEACHER_PROTOCOL = "blind_math_solver_v3_20260905:ROLE_A:training_text"


@dataclass(frozen=True)
class DifficultyCalibrator:
    sorted_nlls: tuple[float, ...]
    fingerprint: str

    @classmethod
    def from_values(cls, values, fingerprint, minimum=64):
        if minimum < 32 or len(values) < minimum:
            raise ValueError(f"Need at least {minimum} calibration examples (minimum floor 32)")
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("NLL must be finite and nonnegative")
        return cls(tuple(sorted(values)), fingerprint)

    def percentile(self, nll):
        if not math.isfinite(nll) or nll < 0:
            raise ValueError("invalid NLL")
        return bisect_right(self.sorted_nlls, nll) / len(self.sorted_nlls)


def calibration_fingerprint(worker, pool):
    return stable_hash({"worker": worker, "teacher_solution_protocol": TEACHER_PROTOCOL,
                        "calibration_dataset_hash": stable_hash(pool), "metric_version": METRIC_VERSION,
                        "loss_normalization": "response_token_mean"})


def classify_difficulty(value):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid percentile")
    if value < .05:
        return "VERY_EASY"
    if value < .15:
        return "EASY"
    if value <= .90:
        return "BROAD_TARGET"
    if value <= .97:
        return "HARD"
    return "EXTREME"
