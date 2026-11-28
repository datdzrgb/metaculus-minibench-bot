"""CLI entry point for the Metaculus MiniBench & FutureEval forecasting bot."""

from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Literal

from dotenv import load_dotenv

from bot.helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

load_dotenv()
silence_noisy_dependencies()

from forecasting_tools import ApiFilter, MetaculusClient  # noqa: E402

from bot.config import detect_default_config  # noqa: E402
from bot.forecaster import MiniBenchEnsembleBot  # noqa: E402
from bot.local_test import build_sample_questions  # noqa: E402

_MAX_TOURNAMENT_QUESTIONS = 1000


async def _forecast_all_open_in_tournament(
    bot: MiniBenchEnsembleBot,
    client: MetaculusClient,
    tournament_id: int | str,
) -> list:
    """Paginate through every open question in a tournament (beyond the 100-post first page)."""
    api_filter = ApiFilter(
        allowed_tournaments=[tournament_id],
        allowed_statuses=["open"],
        group_question_mode="unpack_subquestions",
    )
    questions = await client.get_questions_matching_filter(
        api_filter,
        num_questions=_MAX_TOURNAMENT_QUESTIONS,
        error_if_question_target_missed=False,
    )
    return list(await bot.forecast_questions(questions, return_exceptions=True))

RunMode = Literal[
    "tournament",
    "minibench",
    "fall",
    "metaculus_cup",
    "test_questions",
    "local_test",
]

TOURNAMENT_URLS: dict[str, str] = {
    "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
    "minibench": "https://www.metaculus.com/tournament/minibench/",
    "fall": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
    "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
    "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Metaculus MiniBench & FutureEval ensemble forecasting bot"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=[
            "tournament",
            "minibench",
            "fall",
            "metaculus_cup",
            "test_questions",
            "local_test",
        ],
        default="tournament",
        help="Target tournament or test suite (default: tournament = Fall + MiniBench)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate forecasts without publishing to Metaculus",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic mock LLM/research outputs (no API keys needed; only for local_test)",
    )
    parser.add_argument(
        "--save-reports",
        type=str,
        default=None,
        help="Optional directory path to save JSON forecast reports",
    )
    return parser.parse_args()


async def run_bot(
    *,
    mode: RunMode,
    dry_run: bool,
    mock: bool,
    save_reports: str | None,
) -> list:
    if mock and mode != "local_test":
        raise ValueError("--mock is only supported with --mode local_test")

    will_publish = (not dry_run) and (mode != "local_test") and (not mock)
    config = detect_default_config()

    check_environment(
        require_metaculus_token=(mode != "local_test"),
        require_llm_key=(not mock),
        strict=True,
    )
    print_startup_banner(
        mode,
        will_publish=will_publish,
        ensemble_models=config.ensemble_models,
        research_sources=(["mock"] if mock else config.active_research_sources()),
    )

    bot = MiniBenchEnsembleBot(
        config=config,
        mock_mode=mock,
        publish_reports_to_metaculus=will_publish,
        folder_to_save_reports_to=save_reports,
        skip_previously_forecasted_questions=(
            mode in ("tournament", "minibench", "fall")
        ),
        extra_metadata_in_explanation=True,
    )

    if mode == "local_test":
        questions = build_sample_questions()
        reports = await bot.forecast_questions(questions, return_exceptions=True)
    else:
        client = MetaculusClient()
        if mode == "tournament":
            seasonal = await _forecast_all_open_in_tournament(
                bot, client, client.CURRENT_AI_COMPETITION_ID
            )
            minibench = await _forecast_all_open_in_tournament(
                bot, client, client.CURRENT_MINIBENCH_ID
            )
            reports = list(seasonal) + list(minibench)
        elif mode == "minibench":
            reports = await _forecast_all_open_in_tournament(
                bot, client, client.CURRENT_MINIBENCH_ID
            )
        elif mode == "fall":
            reports = await _forecast_all_open_in_tournament(
                bot, client, client.CURRENT_AI_COMPETITION_ID
            )
        elif mode == "metaculus_cup":
            reports = await _forecast_all_open_in_tournament(
                bot, client, client.CURRENT_METACULUS_CUP_ID
            )
        elif mode == "test_questions":
            reports = await _forecast_all_open_in_tournament(
                bot, client, "bot-testing-area"
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    bot.log_report_summary(reports)
    print_run_summary_banner(
        reports,
        will_publish=will_publish,
        tournament_url=TOURNAMENT_URLS.get(mode),
    )
    return list(reports)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    asyncio.run(
        run_bot(
            mode=args.mode,
            dry_run=args.dry_run,
            mock=args.mock,
            save_reports=args.save_reports,
        )
    )


if __name__ == "__main__":
    main()
