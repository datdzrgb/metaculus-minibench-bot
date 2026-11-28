"""End-to-end async tests for MiniBenchEnsembleBot across all question types."""

from __future__ import annotations

import pytest
from forecasting_tools import (
    BinaryReport,
    ForecastReport,
    MultipleChoiceReport,
    NumericReport,
)

from bot.config import BotConfig
from bot.forecaster import MiniBenchEnsembleBot
from bot.local_test import build_sample_questions


@pytest.mark.asyncio
async def test_local_sample_suite_all_question_types() -> None:
    config = BotConfig(
        ensemble_models=("mock/model-a", "mock/model-b", "mock/model-c"),
        parser_model="mock/parser",
        research_model=None,
        use_asknews=False,
        use_web_research=False,
    )
    bot = MiniBenchEnsembleBot(
        config=config,
        mock_mode=True,
        publish_reports_to_metaculus=False,
    )
    questions = build_sample_questions()
    reports = await bot.forecast_questions(questions, return_exceptions=False)

    assert len(reports) == len(questions)
    assert all(isinstance(r, ForecastReport) for r in reports)

    binary_reports = [r for r in reports if isinstance(r, BinaryReport)]
    mc_reports = [r for r in reports if isinstance(r, MultipleChoiceReport)]
    numeric_reports = [r for r in reports if isinstance(r, NumericReport)]

    assert len(binary_reports) == 1
    assert 0.01 <= binary_reports[0].prediction <= 0.99

    assert len(mc_reports) == 1
    mc_sum = sum(o.probability for o in mc_reports[0].prediction.predicted_options)
    assert mc_sum == pytest.approx(1.0, abs=1e-6)

    assert len(numeric_reports) == 3
    for nr in numeric_reports:
        cdf = nr.prediction.get_cdf()
        assert len(cdf) == (nr.question.cdf_size or 201)
        # Verify strictly increasing
        for i in range(1, len(cdf)):
            assert cdf[i].percentile > cdf[i - 1].percentile


@pytest.mark.asyncio
async def test_ensemble_survives_single_model_failure() -> None:
    config = BotConfig(
        ensemble_models=("mock/good-1", "mock/failing", "mock/good-2"),
        parser_model="mock/parser",
        research_model=None,
        use_asknews=False,
        use_web_research=False,
    )

    class FlakyBot(MiniBenchEnsembleBot):
        async def _run_forecast_on_binary(self, question, research):
            if self._active_model_name() == "mock/failing":
                raise RuntimeError("Simulated API timeout")
            return await super()._run_forecast_on_binary(question, research)

    bot = FlakyBot(
        config=config,
        mock_mode=True,
        publish_reports_to_metaculus=False,
    )
    binary_q = build_sample_questions()[0]
    reports = await bot.forecast_questions([binary_q], return_exceptions=False)
    assert len(reports) == 1
    assert isinstance(reports[0], BinaryReport)
    assert 0.01 <= reports[0].prediction <= 0.99
