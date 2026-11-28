"""Built-in realistic MiniBench / FutureEval test questions for local verification."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from forecasting_tools import (
    BinaryQuestion,
    DiscreteQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
)


def build_sample_questions() -> list[MetaculusQuestion]:
    """Return 5 representative questions across every FutureEval / MiniBench format."""
    now = datetime.now(timezone.utc)
    close_time = now + timedelta(days=10)
    resolve_time = now + timedelta(days=14)

    binary_q = BinaryQuestion(
        question_text="Will the US 10-Year Treasury yield close above 4.50% on December 11, 2026?",
        background_info=(
            "The 10-Year Treasury constant maturity yield (FRED series DGS10) fluctuates "
            "daily with Federal Reserve expectations, inflation prints, and fiscal outlook."
        ),
        resolution_criteria=(
            "Resolves Yes if FRED series DGS10 reports a value strictly greater than 4.50 "
            "for 2026-12-11; otherwise resolves No."
        ),
        fine_print="If markets are closed on 2026-12-11, use the immediately preceding trading day.",
        page_url="https://www.metaculus.com/questions/local-test-binary-1/",
        api_json={},
        published_time=now - timedelta(hours=1),
        close_time=close_time,
        scheduled_resolution_time=resolve_time,
    )

    mc_q = MultipleChoiceQuestion(
        question_text="Which AI lab will hold #1 on the LMSYS Chatbot Arena overall leaderboard on December 15, 2026?",
        options=["OpenAI", "Anthropic", "Google", "Other"],
        background_info=(
            "The Chatbot Arena leaderboard ranks frontier LLMs via blind human pairwise comparisons."
        ),
        resolution_criteria=(
            "Resolves to the organization whose model holds the sole #1 Elo score on the "
            "overall leaderboard snapshot taken on 2026-12-15 00:00 UTC."
        ),
        fine_print="Ties are broken by higher lower-confidence-bound Elo.",
        page_url="https://www.metaculus.com/questions/local-test-mc-2/",
        api_json={},
        published_time=now - timedelta(hours=1),
        close_time=close_time,
        scheduled_resolution_time=resolve_time,
    )

    numeric_linear_q = NumericQuestion(
        question_text="What will the S&P 500 closing price be on December 11, 2026?",
        background_info="The S&P 500 index tracks 500 large-cap US equities.",
        resolution_criteria="Resolves to the official closing value of ^GSPC on 2026-12-11.",
        fine_print="Reported in index points.",
        page_url="https://www.metaculus.com/questions/local-test-numeric-3/",
        api_json={},
        lower_bound=4500.0,
        upper_bound=7500.0,
        open_lower_bound=True,
        open_upper_bound=True,
        unit_of_measure="points",
        cdf_size=201,
        published_time=now - timedelta(hours=1),
        close_time=close_time,
        scheduled_resolution_time=resolve_time,
    )

    numeric_log_q = NumericQuestion(
        question_text="How many daily active GitHub stars will the top trending AI repo gain in 7 days?",
        background_info="Viral open-source AI repositories exhibit heavy-tailed star growth.",
        resolution_criteria="Resolves to the 7-day star gain reported on GitHub Trending.",
        fine_print="Log-scaled question with open upper bound and closed lower bound at 100.",
        page_url="https://www.metaculus.com/questions/local-test-numeric-log-4/",
        api_json={},
        lower_bound=100.0,
        upper_bound=50000.0,
        zero_point=0.0,
        open_lower_bound=False,
        open_upper_bound=True,
        unit_of_measure="stars",
        cdf_size=201,
        published_time=now - timedelta(hours=1),
        close_time=close_time,
        scheduled_resolution_time=resolve_time,
    )

    discrete_q = DiscreteQuestion(
        question_text="How many orbital rocket launches will SpaceX complete in the next 14 days?",
        background_info="SpaceX typically averages 2 to 4 Falcon 9 launches per week.",
        resolution_criteria="Counts all SpaceX orbital launch attempts reaching liftoff in the 14-day window.",
        fine_print="Integer outcome between 0 and 15.",
        page_url="https://www.metaculus.com/questions/local-test-discrete-5/",
        api_json={},
        lower_bound=-0.5,
        upper_bound=15.5,
        nominal_lower_bound=0.0,
        nominal_upper_bound=15.0,
        open_lower_bound=False,
        open_upper_bound=True,
        unit_of_measure="launches",
        cdf_size=17,
        published_time=now - timedelta(hours=1),
        close_time=close_time,
        scheduled_resolution_time=resolve_time,
    )

    return [binary_q, mc_q, numeric_linear_q, numeric_log_q, discrete_q]
