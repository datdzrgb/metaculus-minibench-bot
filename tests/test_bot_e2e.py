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


@pytest.mark.asyncio
async def test_asknews_calls_are_serialized(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import bot.research as research_mod

    active = 0
    max_active = 0

    class FakeAskNewsSearcher:
        async def get_formatted_news_async(self, query: str) -> str:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.02)
            active -= 1
            return f"news for {query}"

    monkeypatch.setattr(research_mod, "AskNewsSearcher", FakeAskNewsSearcher)
    monkeypatch.setattr(research_mod, "_ASKNEWS_COOLDOWN_SECONDS", 0.0)
    monkeypatch.setattr(research_mod, "_LAST_ASKNEWS_FINISH", 0.0)

    questions = build_sample_questions()[:2]
    results = await asyncio.gather(
        research_mod._fetch_asknews(questions[0]),
        research_mod._fetch_asknews(questions[1]),
    )
    assert max_active == 1
    assert all(r.startswith("news for ") for r in results)


@pytest.mark.asyncio
async def test_partial_conditional_question_not_skipped_on_rerun() -> None:
    from forecasting_tools import BinaryQuestion, ConditionalQuestion

    def _make_bin(url: str, already: bool) -> BinaryQuestion:
        return BinaryQuestion(
            question_text=f"Q {url}",
            page_url=url,
            api_json={},
            already_forecasted=already,
        )

    partial_cond = ConditionalQuestion(
        question_text="Partial conditional",
        page_url="https://example.com/cond-partial",
        api_json={},
        already_forecasted=True,  # mimics forecasting-tools OR behavior
        parent=_make_bin("https://example.com/p", False),
        child=_make_bin("https://example.com/c", False),
        question_yes=_make_bin("https://example.com/y", True),
        question_no=_make_bin("https://example.com/n", False),
    )
    complete_cond = ConditionalQuestion(
        question_text="Complete conditional",
        page_url="https://example.com/cond-complete",
        api_json={},
        already_forecasted=True,
        parent=_make_bin("https://example.com/p2", True),
        child=_make_bin("https://example.com/c2", True),
        question_yes=_make_bin("https://example.com/y2", True),
        question_no=_make_bin("https://example.com/n2", True),
    )

    assert MiniBenchEnsembleBot._is_question_fully_forecasted(partial_cond) is False
    assert MiniBenchEnsembleBot._is_question_fully_forecasted(complete_cond) is True

    config = BotConfig(
        ensemble_models=("mock/model-a",),
        parser_model="mock/parser",
        research_model=None,
        use_asknews=False,
        use_web_research=False,
    )
    bot = MiniBenchEnsembleBot(
        config=config,
        mock_mode=True,
        publish_reports_to_metaculus=False,
        skip_previously_forecasted_questions=True,
    )
    reports = await bot.forecast_questions(
        [partial_cond, complete_cond], return_exceptions=False
    )
    assert len(reports) == 1
    assert reports[0].question.page_url == "https://example.com/cond-partial"


@pytest.mark.asyncio
async def test_reused_conditional_parent_exports_reports_cleanly(tmp_path) -> None:
    from datetime import datetime, timezone
    from forecasting_tools import BinaryQuestion, ConditionalQuestion
    from forecasting_tools.data_models.questions import BinaryTimestampedPrediction

    parent_q = BinaryQuestion(
        question_text="Parent event",
        page_url="https://example.com/parent",
        api_json={},
        already_forecasted=True,
        previous_forecasts=[
            BinaryTimestampedPrediction(
                prediction_in_decimal=0.65,
                timestamp=datetime.now(timezone.utc),
                timestamp_end=None,
            )
        ],
    )
    child_q = BinaryQuestion(
        question_text="Child event",
        page_url="https://example.com/child",
        api_json={},
    )
    cond_q = ConditionalQuestion(
        question_text="Conditional with reaffirmed parent",
        page_url="https://example.com/cond-export",
        api_json={},
        parent=parent_q,
        child=child_q,
        question_yes=BinaryQuestion(
            question_text="Child if yes",
            page_url="https://example.com/yes",
            api_json={},
        ),
        question_no=BinaryQuestion(
            question_text="Child if no",
            page_url="https://example.com/no",
            api_json={},
        ),
    )

    config = BotConfig(
        ensemble_models=("mock/model-a",),
        parser_model="mock/parser",
        research_model=None,
        use_asknews=False,
        use_web_research=False,
    )
    bot = MiniBenchEnsembleBot(
        config=config,
        mock_mode=True,
        publish_reports_to_metaculus=False,
        folder_to_save_reports_to=str(tmp_path),
    )
    reports = await bot.forecast_questions([cond_q], return_exceptions=False)
    assert len(reports) == 1
    saved_files = list(tmp_path.glob("*.json"))
    assert len(saved_files) == 1


def test_default_config_uses_free_models_and_free_news(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from bot.config import detect_default_config

    for var in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "PERPLEXITY_API_KEY",
        "ASKNEWS_CLIENT_ID",
        "ASKNEWS_SECRET",
        "ASKNEWS_API_KEY",
        "FORECAST_MODELS",
        "PARSER_MODEL",
        "RESEARCH_MODEL",
        "USE_PAID_MODELS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test-key")

    cfg = detect_default_config()
    assert all(m.endswith(":free") or m.endswith("/free") for m in cfg.ensemble_models)
    assert cfg.parser_model.endswith(":free") or cfg.parser_model.endswith("/free")
    assert cfg.research_model is None
    assert cfg.use_free_news is True
    assert cfg.use_asknews is False
    assert cfg.active_research_sources() == ["google_news_rss"]


def test_parse_google_news_rss_extracts_headlines() -> None:
    from bot.research import _parse_google_news_rss

    sample_rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Fed holds rates steady</title>
        <pubDate>Sat, 28 Nov 2026 12:00:00 GMT</pubDate>
        <source>Reuters</source>
      </item>
      <item>
        <title>Treasury yields edge lower</title>
        <pubDate>Sat, 28 Nov 2026 11:00:00 GMT</pubDate>
        <source>Bloomberg</source>
      </item>
    </channel></rss>"""
    parsed = _parse_google_news_rss(sample_rss, max_items=5)
    assert "Fed holds rates steady (Reuters | Sat, 28 Nov 2026 12:00:00 GMT)" in parsed
    assert "Treasury yields edge lower (Bloomberg | Sat, 28 Nov 2026 11:00:00 GMT)" in parsed
