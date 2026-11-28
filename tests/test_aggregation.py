"""Unit tests for binary, multiple-choice, and PCHIP numeric/discrete aggregation."""

from __future__ import annotations

import numpy as np
import pytest
from forecasting_tools import (
    DiscreteQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
)

from bot.aggregation import (
    aggregate_binary,
    aggregate_multiple_choice,
    aggregate_numeric,
    build_pchip_cdf_percentiles,
)


def test_aggregate_binary_median_and_clipping() -> None:
    # Outlier (0.999) should not pull the median off 0.35
    assert aggregate_binary([0.30, 0.35, 0.999]) == pytest.approx(0.35)
    # Extreme values are safely clipped to [0.01, 0.99]
    assert aggregate_binary([0.0, 0.001, 0.002]) == pytest.approx(0.01)
    assert aggregate_binary([0.995, 0.999, 1.0]) == pytest.approx(0.99)


def test_aggregate_multiple_choice_renormalizes_and_floors() -> None:
    options = ["A", "B", "C"]
    preds = [
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.80),
                PredictedOption(option_name="B", probability=0.20),
                PredictedOption(option_name="C", probability=0.00),
            ]
        ),
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.70),
                PredictedOption(option_name="B", probability=0.30),
                PredictedOption(option_name="C", probability=0.00),
            ]
        ),
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.10),
                PredictedOption(option_name="B", probability=0.10),
                PredictedOption(option_name="C", probability=0.80),
            ]
        ),
    ]
    agg = aggregate_multiple_choice(preds, options, floor=0.005)
    probs = {o.option_name: o.probability for o in agg.predicted_options}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-9)
    assert probs["C"] >= 0.005 - 1e-12  # Strictly respects floor
    assert probs["A"] > probs["B"] > probs["C"]


def test_aggregate_multiple_choice_floor_preserved_when_medians_exceed_one() -> None:
    options = ["A", "B", "C", "D"]
    # Each member sums to 1.0, yet medians are [0.50, 0.50, 0.50, 0.0] -> floored sum 1.505 > 1.0
    preds = [
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.50),
                PredictedOption(option_name="B", probability=0.50),
                PredictedOption(option_name="C", probability=0.00),
                PredictedOption(option_name="D", probability=0.00),
            ]
        ),
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.50),
                PredictedOption(option_name="B", probability=0.00),
                PredictedOption(option_name="C", probability=0.50),
                PredictedOption(option_name="D", probability=0.00),
            ]
        ),
        PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name="A", probability=0.00),
                PredictedOption(option_name="B", probability=0.50),
                PredictedOption(option_name="C", probability=0.50),
                PredictedOption(option_name="D", probability=0.00),
            ]
        ),
    ]
    agg = aggregate_multiple_choice(preds, options, floor=0.005)
    probs = {o.option_name: o.probability for o in agg.predicted_options}
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(p >= 0.005 - 1e-12 for p in probs.values())


def _check_cdf_valid(
    dist: NumericDistribution, *, open_lower: bool, open_upper: bool, expected_len: int
) -> None:
    cdf = dist.get_cdf()
    assert len(cdf) == expected_len
    ys = np.array([p.percentile for p in cdf], dtype=float)
    diffs = np.diff(ys)
    assert np.all(diffs > 0), f"CDF not strictly increasing: min diff={diffs.min()}"
    if open_lower:
        assert ys[0] >= 0.001 - 1e-9
    else:
        assert ys[0] == pytest.approx(0.0, abs=1e-9)
    if open_upper:
        assert ys[-1] <= 0.999 + 1e-9
    else:
        assert ys[-1] == pytest.approx(1.0, abs=1e-9)


def test_aggregate_numeric_open_bounds_pchip() -> None:
    q = NumericQuestion(
        question_text="Test linear open numeric",
        page_url="https://example.com/q1",
        api_json={},
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=True,
        open_upper_bound=True,
        cdf_size=201,
    )
    dists = [
        NumericDistribution.from_question(
            [
                Percentile(percentile=0.10, value=20.0 + shift),
                Percentile(percentile=0.25, value=35.0 + shift),
                Percentile(percentile=0.50, value=50.0 + shift),
                Percentile(percentile=0.75, value=65.0 + shift),
                Percentile(percentile=0.90, value=80.0 + shift),
            ],
            q,
            standardize_cdf=True,
        )
        for shift in (-5.0, 0.0, 8.0)
    ]
    agg = aggregate_numeric(dists, q)
    _check_cdf_valid(agg, open_lower=True, open_upper=True, expected_len=201)


def test_aggregate_numeric_log_scale_closed_lower() -> None:
    q = NumericQuestion(
        question_text="Test log numeric",
        page_url="https://example.com/q2",
        api_json={},
        lower_bound=10.0,
        upper_bound=10000.0,
        zero_point=0.0,
        open_lower_bound=False,
        open_upper_bound=True,
        cdf_size=201,
    )
    dists = [
        NumericDistribution.from_question(
            [
                Percentile(percentile=0.10, value=50.0 * mult),
                Percentile(percentile=0.40, value=300.0 * mult),
                Percentile(percentile=0.60, value=800.0 * mult),
                Percentile(percentile=0.90, value=3000.0 * mult),
            ],
            q,
            standardize_cdf=True,
        )
        for mult in (0.8, 1.0, 1.3)
    ]
    agg = aggregate_numeric(dists, q)
    _check_cdf_valid(agg, open_lower=False, open_upper=True, expected_len=201)


def test_aggregate_discrete_question() -> None:
    q = DiscreteQuestion(
        question_text="Test discrete",
        page_url="https://example.com/q3",
        api_json={},
        lower_bound=-0.5,
        upper_bound=10.5,
        nominal_lower_bound=0.0,
        nominal_upper_bound=10.0,
        open_lower_bound=False,
        open_upper_bound=True,
        cdf_size=12,
    )
    dists = [
        NumericDistribution.from_question(
            [
                Percentile(percentile=0.10, value=1.0 + s),
                Percentile(percentile=0.50, value=4.0 + s),
                Percentile(percentile=0.90, value=7.0 + s),
            ],
            q,
            standardize_cdf=True,
        )
        for s in (-0.5, 0.0, 1.0)
    ]
    agg = aggregate_numeric(dists, q)
    _check_cdf_valid(agg, open_lower=False, open_upper=True, expected_len=12)


def test_build_pchip_handles_duplicate_x_values() -> None:
    q = NumericQuestion(
        question_text="Test duplicate x",
        page_url="https://example.com/q4",
        api_json={},
        lower_bound=0.0,
        upper_bound=10.0,
        open_lower_bound=False,
        open_upper_bound=False,
        cdf_size=51,
    )
    cdf = build_pchip_cdf_percentiles(
        [
            Percentile(percentile=0.10, value=5.0),
            Percentile(percentile=0.50, value=5.0),
            Percentile(percentile=0.90, value=5.0),
        ],
        q,
    )
    ys = np.array([p.percentile for p in cdf])
    assert len(ys) == 51
    assert np.all(np.diff(ys) > 0)
    assert ys[0] == pytest.approx(0.0)
    assert ys[-1] == pytest.approx(1.0)


def test_build_pchip_handles_duplicate_closed_bound_percentiles() -> None:
    q = NumericQuestion(
        question_text="Test duplicate closed bounds",
        page_url="https://example.com/q5",
        api_json={},
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
        cdf_size=51,
    )
    # Multiple percentiles pinned at closed lower and upper bounds
    cdf = build_pchip_cdf_percentiles(
        [
            Percentile(percentile=0.05, value=0.0),
            Percentile(percentile=0.10, value=0.0),
            Percentile(percentile=0.50, value=50.0),
            Percentile(percentile=0.80, value=100.0),
            Percentile(percentile=0.90, value=100.0),
            Percentile(percentile=0.95, value=100.0),
        ],
        q,
    )
    ys = np.array([p.percentile for p in cdf])
    assert len(ys) == 51
    assert np.all(np.diff(ys) > 0)
    assert ys[0] == pytest.approx(0.0)
    assert ys[-1] == pytest.approx(1.0)


def test_aggregate_numeric_preserves_narrow_distribution_mass() -> None:
    q = NumericQuestion(
        question_text="Test narrow numeric distribution",
        page_url="https://example.com/q6",
        api_json={},
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=True,
        open_upper_bound=True,
        cdf_size=201,
    )
    narrow_dist = NumericDistribution.from_question(
        [
            Percentile(percentile=0.10, value=41.5),
            Percentile(percentile=0.50, value=42.5),
            Percentile(percentile=0.90, value=43.5),
        ],
        q,
        standardize_cdf=True,
    )
    agg = aggregate_numeric([narrow_dist, narrow_dist, narrow_dist], q)
    _check_cdf_valid(agg, open_lower=True, open_upper=True, expected_len=201)
    cdf = agg.get_cdf()
    # Grid index 83 is x=41.5, index 87 is x=43.5 (4 bins; Metaculus max PMF/bin ~0.18 => ~0.67 vs ~0.32 if downsampled)
    mass_in_interval = cdf[87].percentile - cdf[83].percentile
    assert mass_in_interval > 0.60, f"Narrow mass was smeared: {mass_in_interval}"


def test_build_pchip_preserves_mass_when_all_percentiles_at_closed_bound() -> None:
    q = NumericQuestion(
        question_text="All percentiles at closed bound",
        page_url="https://example.com/q7",
        api_json={},
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
        cdf_size=51,
    )
    upper_cdf = build_pchip_cdf_percentiles(
        [
            Percentile(percentile=0.10, value=100.0),
            Percentile(percentile=0.50, value=100.0),
            Percentile(percentile=0.90, value=100.0),
        ],
        q,
    )
    # Median must stay near upper bound, not collapse to midpoint (50.0)
    assert upper_cdf[25].percentile < 0.25
    lower_cdf = build_pchip_cdf_percentiles(
        [
            Percentile(percentile=0.10, value=0.0),
            Percentile(percentile=0.50, value=0.0),
            Percentile(percentile=0.90, value=0.0),
        ],
        q,
    )
    assert lower_cdf[25].percentile > 0.75


def test_aggregate_numeric_preserves_closed_bound_near_edge_mass() -> None:
    q = NumericQuestion(
        question_text="Closed bound near-edge mass",
        page_url="https://example.com/q8",
        api_json={},
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
        cdf_size=201,
    )
    # Forecast concentrated near lower bound (x=0.5 is grid[1], inside SDK's 1% buffer)
    edge_dist = NumericDistribution.from_question(
        [
            Percentile(percentile=0.15, value=0.5),
            Percentile(percentile=0.50, value=2.0),
            Percentile(percentile=0.90, value=10.0),
        ],
        q,
        standardize_cdf=False,
    )
    agg = aggregate_numeric([edge_dist, edge_dist, edge_dist], q)
    _check_cdf_valid(agg, open_lower=False, open_upper=False, expected_len=201)
    cdf = agg.get_cdf()
    # grid[1] (x=0.5) should keep ~0.15 mass rather than being halved by SDK buffer clamping
    assert cdf[1].percentile == pytest.approx(0.15, abs=0.02)
