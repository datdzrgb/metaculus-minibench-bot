"""Runtime helpers: env validation, startup/summary banners, and warning suppression."""

from __future__ import annotations

import logging
import os
import sys
import warnings
from typing import Any, Sequence

_PLACEHOLDER_ENV_VALUES = {
    "1234567890",
    "REPLACE_ME",
    "your-token-here",
    "your-api-key-here",
}


def is_real_env(name: str) -> bool:
    val = os.getenv(name)
    return bool(val and val.strip() and val.strip() not in _PLACEHOLDER_ENV_VALUES)


def silence_noisy_dependencies() -> None:
    """Suppress noisy upstream warnings. Call before importing forecasting_tools."""
    warnings.filterwarnings("ignore", message=r".*does not support cost tracking.*")
    logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(
        logging.ERROR
    )
    try:
        from streamlit.logger import set_log_level

        set_log_level("error")
    except ImportError:
        pass
    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.WARNING)
    litellm_logger.propagate = False


def check_environment(
    *,
    require_metaculus_token: bool = True,
    require_llm_key: bool = True,
    strict: bool = True,
) -> list[str]:
    """Verify required credentials are set. Returns list of problems."""
    problems: list[str] = []

    if require_metaculus_token and not is_real_env("METACULUS_TOKEN"):
        problems.append(
            "METACULUS_TOKEN is missing or still a placeholder. "
            "Create a bot at https://www.metaculus.com/futureeval/participate/"
        )

    if require_llm_key:
        has_llm_key = any(
            is_real_env(k)
            for k in (
                "OPENROUTER_API_KEY",
                "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY",
                "GOOGLE_API_KEY",
            )
        )
        if not has_llm_key:
            problems.append(
                "No LLM API key set. Set OPENROUTER_API_KEY (free Metaculus credits: "
                "https://forms.gle/aQdYMq9Pisrf1v7d8), OPENAI_API_KEY, ANTHROPIC_API_KEY, "
                "or GOOGLE_API_KEY."
            )

    if problems:
        print("Setup problems:")
        for p in problems:
            print(f"  - {p}")
        if strict:
            sys.exit(1)

    return problems


def print_startup_banner(
    run_mode: str,
    will_publish: bool,
    ensemble_models: Sequence[str],
    research_sources: Sequence[str],
) -> None:
    publish = "publish=yes" if will_publish else "publish=no (dry run)"
    models_str = ", ".join(ensemble_models)
    research_str = ", ".join(research_sources) if research_sources else "none"
    print(f"Running mode={run_mode} | {publish}")
    print(f"Ensemble ({len(ensemble_models)}): {models_str}")
    print(f"Research: {research_str}\n")


def print_run_summary_banner(
    forecast_reports: Sequence[Any],
    will_publish: bool,
    tournament_url: str | None = None,
) -> None:
    """Print an end-of-run summary that survives log filtering."""
    from forecasting_tools import ForecastReport

    valid = [r for r in forecast_reports if isinstance(r, ForecastReport)]
    exceptions = [r for r in forecast_reports if isinstance(r, BaseException)]
    banner = "=" * 80

    print()
    print(banner)

    if not forecast_reports:
        print("No new questions to forecast on this run.")
        print(banner)
        print()
        return

    if valid and not exceptions:
        verb = "submitted" if will_publish else "produced (dry run)"
        print(f"Bot {verb} {len(valid)} forecast(s).")
    elif valid and exceptions:
        print(f"Partial: {len(valid)} succeeded, {len(exceptions)} failed.")
    else:
        print(f"All {len(exceptions)} attempt(s) failed.")

    if valid:
        print()
        for r in valid:
            note = f"  ({len(r.errors)} minor error(s))" if r.errors else ""
            print(f"  [OK] {r.question.page_url}{note}")
        if will_publish and tournament_url:
            print(f"\n  Tournament: {tournament_url}")

    if exceptions:
        print()
        for exc in exceptions:
            msg = str(exc)
            if len(msg) > 200:
                msg = msg[:200] + "..."
            print(f"  [ERR] {type(exc).__name__}: {msg}")

    print(banner)
    print()
