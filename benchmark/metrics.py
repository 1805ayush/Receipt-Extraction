from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Bin:
    lo: float
    hi: float
    midpoint: float
    avg_confidence: float   # mean of confidences that fell in this bin
    avg_accuracy: float     # fraction of those predictions that were correct
    count: int              # number of predictions in this bin


def _validate(pairs: list[tuple[float, bool]]) -> None:
    for i, (c, ok) in enumerate(pairs):
        if not (0.0 <= c <= 1.0):
            raise ValueError(f"pair[{i}] confidence {c} not in [0,1]")
        if not isinstance(ok, bool):
            raise ValueError(f"pair[{i}] is_correct is {type(ok).__name__}, expected bool")


def reliability_bins(
    pairs: list[tuple[float, bool]],
    bins: int = 10,
) -> list[Bin]:
    _validate(pairs)
    if bins < 1:
        raise ValueError("bins must be >= 1")

    width = 1.0 / bins
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for c, ok in pairs:
        idx = min(int(c / width), bins - 1)  # last bin includes 1.0
        buckets[idx].append((c, ok))

    out: list[Bin] = []
    for i, bucket in enumerate(buckets):
        lo, hi = i * width, (i + 1) * width
        mid = (lo + hi) / 2
        if not bucket:
            out.append(Bin(lo=lo, hi=hi, midpoint=mid,
                           avg_confidence=mid, avg_accuracy=0.0, count=0))
            continue
        n = len(bucket)
        avg_c = sum(c for c, _ in bucket) / n
        avg_a = sum(1 for _, ok in bucket if ok) / n
        out.append(Bin(lo=lo, hi=hi, midpoint=mid,
                       avg_confidence=avg_c, avg_accuracy=avg_a, count=n))
    return out


def expected_calibration_error(
    pairs: list[tuple[float, bool]],
    bins: int = 10,
) -> float:
    _validate(pairs)
    if not pairs:
        return 0.0
    n_total = len(pairs)
    total = 0.0
    for b in reliability_bins(pairs, bins):
        if b.count == 0:
            continue
        total += (b.count / n_total) * abs(b.avg_confidence - b.avg_accuracy)
    return total


def brier_score(pairs: list[tuple[float, bool]]) -> float:
    _validate(pairs)
    if not pairs:
        return 0.0
    return sum((c - (1.0 if ok else 0.0)) ** 2 for c, ok in pairs) / len(pairs)


def summary(pairs: list[tuple[float, bool]], bins: int = 10) -> dict:
    _validate(pairs)
    n = len(pairs)
    accuracy = sum(1 for _, ok in pairs if ok) / n if n else 0.0
    avg_conf = sum(c for c, _ in pairs) / n if n else 0.0
    return {
        "n": n,
        "accuracy": accuracy,
        "avg_confidence": avg_conf,
        "ece": expected_calibration_error(pairs, bins=bins),
        "brier": brier_score(pairs),
    }