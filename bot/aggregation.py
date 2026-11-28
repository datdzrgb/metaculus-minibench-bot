"""Calibrated ensemble aggregation and PCHIP CDF smoothing for Metaculus questions."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
from forecasting_tools import (
    DateQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)
from forecasting_tools.data_models.numeric_report import NumericDefaults
from scipy.interpolate import PchipInterpolator

logger = logging.getLogger(__name__)

# Metaculus CDF constraints:
# - Strictly increasing inside the domain (min step >= 5e-5; we use 1e-4 safety margin)
# - Open lower bound: cdf[0] >= 0.001; closed lower bound: cdf[0] == 0.0
# - Open upper bound: cdf[-1] <= 0.999; closed upper bound: cdf[-1] == 1.0
_MIN_CDF_STEP = 1e-4
_OPEN_LOWER_MIN = 0.001
_OPEN_UPPER_MAX = 0.999


class ExactCdfNumericDistribution(NumericDistribution):
    """NumericDistribution backed by an already-validated full-grid CDF."""

    def get_cdf(self) -> list[Percentile]:
        expected_len = self.cdf_size or 201
        if len(self.declared_percentiles) == expected_len:
            return list(self.declared_percentiles)
        return super().get_cdf()


def aggregate_binary(
    predictions: Sequence[float],
    *,
    clip_min: float = 0.01,
    clip_max: float = 0.99,
) -> float:
    """Aggregate binary probabilities using the median and safe proper-scoring clipping."""
    if not predictions:
        raise ValueError("Cannot aggregate empty binary predictions")
    clipped = [float(np.clip(p, clip_min, clip_max)) for p in predictions]
    median_val = float(np.median(clipped))
    return float(np.clip(median_val, clip_min, clip_max))


def aggregate_multiple_choice(
    predictions: Sequence[PredictedOptionList],
    options: Sequence[str],
    *,
    floor: float = 0.005,
) -> PredictedOptionList:
    """Aggregate multiple-choice forecasts via element-wise median, flooring, and renormalization."""
    if not predictions:
        raise ValueError("Cannot aggregate empty multiple-choice predictions")
    if not options:
        raise ValueError("Options list cannot be empty")

    # Ensure floor is feasible given number of options.
    safe_floor = min(floor, 0.5 / len(options))

    raw_medians: list[float] = []
    for opt in options:
        vals: list[float] = []
        for pred in predictions:
            matched = next(
                (o.probability for o in pred.predicted_options if o.option_name == opt),
                None,
            )
            if matched is not None:
                vals.append(float(matched))
        raw_medians.append(float(np.median(vals)) if vals else 1.0 / len(options))

    # Project onto {p >= safe_floor, sum(p) == 1} by keeping safe_floor fixed
    # and distributing the remaining (1 - n * safe_floor) mass proportionally
    # to the excess above safe_floor so no floored option can fall below safe_floor.
    n = len(options)
    remaining_mass = 1.0 - n * safe_floor
    excess = np.maximum(np.array(raw_medians, dtype=float) - safe_floor, 0.0)
    excess_sum = float(np.sum(excess))
    if excess_sum > 0.0:
        normalized = safe_floor + remaining_mass * (excess / excess_sum)
    else:
        normalized = np.full(n, 1.0 / n, dtype=float)

    # Re-enforce exact sum = 1.0 cleanly without violating floor.
    probs = [float(p) for p in normalized]
    diff = 1.0 - sum(probs)
    max_idx = int(np.argmax(probs))
    probs[max_idx] += diff

    return PredictedOptionList(
        predicted_options=[
            PredictedOption(option_name=opt, probability=prob)
            for opt, prob in zip(options, probs, strict=True)
        ]
    )


def _question_grid(question: NumericQuestion | DateQuestion) -> np.ndarray:
    """Return the exact x-axis grid Metaculus expects for a numeric/discrete/date CDF."""
    cdf_size = question.cdf_size or 201
    if isinstance(question, DateQuestion):
        lower = float(question.lower_bound.timestamp())
        upper = float(question.upper_bound.timestamp())
        zero_point = (
            float(question.zero_point.timestamp())
            if question.zero_point is not None
            else None
        )
    else:
        lower = float(question.lower_bound)
        upper = float(question.upper_bound)
        zero_point = (
            float(question.zero_point) if question.zero_point is not None else None
        )

    t = np.linspace(0.0, 1.0, cdf_size)
    if zero_point is not None:
        # Metaculus log-scale mapping:
        # x(t) = zero_point + (lower - zero_point) * ((upper - zero_point) / (lower - zero_point)) ** t
        denom = lower - zero_point
        num = upper - zero_point
        if denom != 0.0 and (num / denom) > 0.0:
            ratio = num / denom
            return zero_point + denom * (ratio**t)
    return lower + (upper - lower) * t


def _enforce_metaculus_cdf_constraints(
    cdf_vals: np.ndarray,
    *,
    open_lower: bool,
    open_upper: bool,
) -> np.ndarray:
    """Project a CDF array onto Metaculus's strictly valid CDF constraints."""
    n = len(cdf_vals)
    y = np.array(cdf_vals, dtype=float)

    lower_target = _OPEN_LOWER_MIN if open_lower else 0.0
    upper_target = _OPEN_UPPER_MAX if open_upper else 1.0

    y = np.clip(y, lower_target, upper_target)
    if not open_lower:
        y[0] = 0.0
    else:
        y[0] = max(y[0], _OPEN_LOWER_MIN)
    if not open_upper:
        y[-1] = 1.0
    else:
        y[-1] = min(y[-1], _OPEN_UPPER_MAX)

    # Guarantee strictly increasing with at least _MIN_CDF_STEP per bin.
    max_feasible_step = (upper_target - lower_target) / max(n - 1, 1) * 0.5
    step = min(_MIN_CDF_STEP, max_feasible_step)

    # Forward pass: enforce y[i] >= y[i-1] + step
    for i in range(1, n):
        min_allowed = y[i - 1] + step
        if y[i] < min_allowed:
            y[i] = min_allowed

    # Backward pass: if forward pass pushed the tail above upper_target, pull back smoothly.
    if y[-1] > upper_target:
        y[-1] = upper_target
    for i in range(n - 2, -1, -1):
        max_allowed = y[i + 1] - step
        if y[i] > max_allowed:
            y[i] = max_allowed

    # Re-pin closed endpoints if needed.
    if not open_lower:
        y[0] = 0.0
    if not open_upper:
        y[-1] = 1.0

    # Enforce Metaculus's maximum per-bin PMF cap while preserving total CDF span
    # and the minimum step so narrow distributions never trigger validation errors.
    if n >= 2:
        max_step = float(
            NumericDefaults.get_max_pmf_value(n, include_wiggle_room=True)
        )
        pmf = np.diff(y)
        if np.any(pmf > max_step):
            total_span = float(y[-1] - y[0])
            # Project pmf onto [step, max_step] with exact sum == total_span.
            for _ in range(20):
                excess = float(np.sum(np.maximum(pmf - max_step, 0.0)))
                if excess <= 1e-12:
                    break
                pmf = np.minimum(pmf, max_step)
                headroom = np.maximum(max_step - pmf, 0.0)
                headroom_sum = float(np.sum(headroom))
                if headroom_sum <= 1e-12:
                    break
                pmf += excess * (headroom / headroom_sum)
            pmf = np.maximum(pmf, step)
            pmf = pmf * (total_span / float(np.sum(pmf)))
            y = np.concatenate([[y[0]], y[0] + np.cumsum(pmf)])
            y[-1] = y[0] + total_span
            if not open_lower:
                y[0] = 0.0
            if not open_upper:
                y[-1] = 1.0

    return y


def build_pchip_cdf_percentiles(
    declared_percentiles: Sequence[Percentile],
    question: NumericQuestion | DateQuestion,
) -> list[Percentile]:
    """
    Build a smooth, strictly monotonic CDF over the question's grid using
    PCHIP (Piecewise Cubic Hermite Interpolating Polynomial) interpolation.
    """
    if not declared_percentiles:
        raise ValueError("declared_percentiles cannot be empty")

    # Sort by percentile and filter out boundary/out-of-range knots on closed bounds
    # so closed anchors (lower, 0.0) / (upper, 1.0) never collide with member knots.
    sorted_p = sorted(declared_percentiles, key=lambda p: p.percentile)

    grid = _question_grid(question)
    lower = float(grid[0])
    upper = float(grid[-1])
    span = max(upper - lower, 1e-9)
    eps = span * 1e-7

    raw_pairs: list[tuple[float, float]] = []
    lower_bound_ys: list[float] = []
    upper_bound_ys: list[float] = []
    for p in sorted_p:
        x = float(p.value)
        y = float(p.percentile)
        if not question.open_lower_bound and x <= lower:
            lower_bound_ys.append(y)
            continue
        if not question.open_upper_bound and x >= upper:
            upper_bound_ys.append(y)
            continue
        raw_pairs.append((x, y))

    # Ensure strictly increasing x values for PchipInterpolator.
    dedup_x: list[float] = []
    dedup_y: list[float] = []
    for x, y in raw_pairs:
        if dedup_x and x <= dedup_x[-1]:
            x = dedup_x[-1] + eps
        dedup_x.append(x)
        dedup_y.append(y)

    # If nudging duplicates pushed any knot onto/past a closed upper bound,
    # compress the interior knots strictly inside (lower, upper).
    if dedup_x and not question.open_upper_bound and dedup_x[-1] >= upper:
        min_x = max(dedup_x[0], lower + eps) if not question.open_lower_bound else dedup_x[0]
        max_x = upper - eps
        if min_x >= max_x:
            min_x = lower + eps
        dedup_x = [float(v) for v in np.linspace(min_x, max_x, len(dedup_x))]

    if not dedup_x:
        # All declared percentiles landed on closed bound(s); preserve mass near
        # the targeted bound(s) rather than centering at the midpoint.
        near_lower = float(grid[1]) if len(grid) > 2 else lower + span * 0.01
        near_upper = float(grid[-2]) if len(grid) > 2 else upper - span * 0.01
        if lower_bound_ys and not upper_bound_ys:
            dedup_x = [near_lower]
            dedup_y = [float(np.clip(max(lower_bound_ys), 0.5, 0.99))]
        elif upper_bound_ys and not lower_bound_ys:
            dedup_x = [near_upper]
            dedup_y = [float(np.clip(min(upper_bound_ys), 0.01, 0.5))]
        elif lower_bound_ys and upper_bound_ys and near_lower < near_upper:
            low_y = float(np.clip(max(lower_bound_ys), 0.05, 0.90))
            high_y = float(np.clip(min(upper_bound_ys), low_y + 0.05, 0.95))
            dedup_x = [near_lower, near_upper]
            dedup_y = [low_y, high_y]
        else:
            dedup_x = [0.5 * (lower + upper)]
            dedup_y = [0.5]

    # Add anchor points outside/at bounds so PCHIP behaves smoothly at the tails.
    if not question.open_lower_bound:
        dedup_x.insert(0, lower)
        dedup_y.insert(0, 0.0)
    elif dedup_x[0] > lower:
        left_anchor = lower - span * 0.25
        dedup_x.insert(0, left_anchor)
        dedup_y.insert(0, max(0.0005, dedup_y[0] * 0.1))

    if not question.open_upper_bound:
        dedup_x.append(upper)
        dedup_y.append(1.0)
    elif dedup_x[-1] < upper:
        right_anchor = upper + span * 0.25
        dedup_x.append(right_anchor)
        dedup_y.append(min(0.9995, 1.0 - (1.0 - dedup_y[-1]) * 0.1))

    # Enforce monotonic y before fitting PCHIP without exceeding 1.0.
    for i in range(1, len(dedup_y)):
        if dedup_y[i] <= dedup_y[i - 1]:
            dedup_y[i] = min(0.9999, dedup_y[i - 1] + 1e-4)
    if not question.open_upper_bound:
        dedup_y[-1] = 1.0

    interpolator = PchipInterpolator(
        np.array(dedup_x, dtype=float),
        np.array(dedup_y, dtype=float),
        extrapolate=True,
    )
    raw_cdf = interpolator(grid)
    valid_cdf = _enforce_metaculus_cdf_constraints(
        raw_cdf,
        open_lower=question.open_lower_bound,
        open_upper=question.open_upper_bound,
    )
    return [
        Percentile(value=float(x), percentile=float(y))
        for x, y in zip(grid, valid_cdf, strict=True)
    ]


def aggregate_numeric(
    predictions: Sequence[NumericDistribution],
    question: NumericQuestion | DateQuestion,
) -> NumericDistribution:
    """
    Aggregate numeric/discrete/date distributions across an ensemble:
    1. Smooth each member's declared percentiles onto the question's grid via PCHIP.
    2. Take the coordinate-wise median CDF across ensemble members (robust to outliers).
    3. Re-enforce Metaculus's strict CDF constraints and return a NumericDistribution.
    """
    if not predictions:
        raise ValueError("Cannot aggregate empty numeric predictions")

    member_cdfs: list[np.ndarray] = []
    grid = _question_grid(question)

    last_exc: Exception | None = None
    for pred in predictions:
        try:
            smoothed = build_pchip_cdf_percentiles(pred.declared_percentiles, question)
            member_cdfs.append(np.array([p.percentile for p in smoothed], dtype=float))
        except Exception as exc:
            logger.warning("Skipping malformed numeric ensemble member: %s", exc)
            last_exc = exc

    if not member_cdfs:
        raise ValueError("All numeric ensemble members failed to smooth") from last_exc

    median_cdf = np.median(np.vstack(member_cdfs), axis=0)
    valid_cdf = _enforce_metaculus_cdf_constraints(
        median_cdf,
        open_lower=question.open_lower_bound,
        open_upper=question.open_upper_bound,
    )

    # Return an exact full-grid NumericDistribution so forecasting-tools does not
    # shift near-bound percentiles inward on closed bounds when building get_cdf().
    full_cdf_percentiles = [
        Percentile(value=float(x_val), percentile=float(p_val))
        for x_val, p_val in zip(grid, valid_cdf, strict=True)
    ]
    is_date = isinstance(question, DateQuestion)
    lower_bound_float = (
        float(question.lower_bound.timestamp())
        if is_date
        else float(question.lower_bound)
    )
    upper_bound_float = (
        float(question.upper_bound.timestamp())
        if is_date
        else float(question.upper_bound)
    )
    zero_point_val = (
        float(question.zero_point.timestamp())
        if (is_date and question.zero_point is not None)
        else question.zero_point
    )
    return ExactCdfNumericDistribution(
        declared_percentiles=full_cdf_percentiles,
        open_upper_bound=question.open_upper_bound,
        open_lower_bound=question.open_lower_bound,
        upper_bound=upper_bound_float,
        lower_bound=lower_bound_float,
        zero_point=zero_point_val,
        cdf_size=question.cdf_size,
        standardize_cdf=False,
        is_date=is_date,
    )
