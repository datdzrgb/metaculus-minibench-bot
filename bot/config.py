"""Model ensemble and research configuration with automatic provider routing."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from bot.helpers import is_real_env

# Zero-cost default ensemble over OpenRouter (:free tier) so the bot runs at $0
# while Metaculus Fall 2026 free LLM credit applications are closed.
DEFAULT_OPENROUTER_FREE_ENSEMBLE: tuple[str, ...] = (
    "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "openrouter/google/gemma-4-31b-it:free",
    "openrouter/openrouter/free",
)
DEFAULT_OPENROUTER_FREE_PARSER = "openrouter/google/gemma-4-26b-a4b-it:free"

# Frontier paid ensemble over OpenRouter (enable via USE_PAID_MODELS=1 or
# FORECAST_MODELS once Metaculus Spring 2027 OpenRouter credits are granted).
PAID_OPENROUTER_ENSEMBLE: tuple[str, ...] = (
    "openrouter/anthropic/claude-opus-5.5",
    "openrouter/openai/gpt-6-sol",
    "openrouter/google/gemini-2.5-pro",
)
PAID_OPENROUTER_PARSER = "openrouter/anthropic/claude-haiku-5.5"
PAID_OPENROUTER_RESEARCHER = "openrouter/perplexity/sonar-pro"

DEFAULT_OPENROUTER_ENSEMBLE = DEFAULT_OPENROUTER_FREE_ENSEMBLE
DEFAULT_OPENROUTER_PARSER = DEFAULT_OPENROUTER_FREE_PARSER
DEFAULT_OPENROUTER_RESEARCHER: str | None = None


@dataclass(frozen=True)
class BotConfig:
    """Configuration for MiniBenchEnsembleBot."""

    ensemble_models: tuple[str, ...] = DEFAULT_OPENROUTER_ENSEMBLE
    parser_model: str = DEFAULT_OPENROUTER_PARSER
    research_model: str | None = DEFAULT_OPENROUTER_RESEARCHER
    use_asknews: bool = False
    use_free_news: bool = True
    use_web_research: bool = False
    temperature: float = 0.25
    timeout_seconds: int = 90
    allowed_tries: int = 3
    max_concurrent_questions: int = 2
    binary_clip_min: float = 0.01
    binary_clip_max: float = 0.99
    mc_floor: float = 0.005
    extra_sources: tuple[str, ...] = field(default_factory=tuple)

    def active_research_sources(self) -> list[str]:
        sources: list[str] = []
        if self.use_free_news:
            sources.append("google_news_rss")
        has_asknews = (
            (is_real_env("ASKNEWS_CLIENT_ID") and is_real_env("ASKNEWS_SECRET"))
            or is_real_env("ASKNEWS_API_KEY")
        )
        if self.use_asknews and has_asknews:
            sources.append("asknews")
        if self.use_web_research and self.research_model:
            sources.append(self.research_model)
        sources.extend(self.extra_sources)
        return sources


def detect_default_config() -> BotConfig:
    """Build a BotConfig from environment variables and available API keys."""
    has_openrouter = is_real_env("OPENROUTER_API_KEY")
    has_openai = is_real_env("OPENAI_API_KEY")
    has_anthropic = is_real_env("ANTHROPIC_API_KEY")
    has_google = is_real_env("GOOGLE_API_KEY")
    has_perplexity = is_real_env("PERPLEXITY_API_KEY")
    has_asknews = (
        (is_real_env("ASKNEWS_CLIENT_ID") and is_real_env("ASKNEWS_SECRET"))
        or is_real_env("ASKNEWS_API_KEY")
    )
    use_paid_models = os.getenv("USE_PAID_MODELS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    env_models = os.getenv("FORECAST_MODELS", "").strip()
    if env_models:
        ensemble = tuple(m.strip() for m in env_models.split(",") if m.strip())
    elif has_openrouter:
        ensemble = (
            PAID_OPENROUTER_ENSEMBLE
            if use_paid_models
            else DEFAULT_OPENROUTER_FREE_ENSEMBLE
        )
    else:
        direct_models: list[str] = []
        if has_anthropic:
            direct_models.append("anthropic/claude-sonnet-4-5-20250929")
        if has_openai:
            direct_models.append("openai/gpt-5")
        if has_google:
            direct_models.append("gemini/gemini-2.5-flash")
        if not direct_models:
            ensemble = DEFAULT_OPENROUTER_FREE_ENSEMBLE
        elif len(direct_models) == 1:
            # Run 3 independent samples of the available model for median stability.
            ensemble = (direct_models[0], direct_models[0], direct_models[0])
        else:
            ensemble = tuple(direct_models)

    env_parser = os.getenv("PARSER_MODEL", "").strip()
    if env_parser:
        parser_model = env_parser
    elif has_openrouter:
        parser_model = (
            PAID_OPENROUTER_PARSER
            if use_paid_models
            else DEFAULT_OPENROUTER_FREE_PARSER
        )
    elif has_openai:
        parser_model = "openai/gpt-4o-mini"
    elif has_anthropic:
        parser_model = "anthropic/claude-haiku-4-5-20251001"
    elif has_google:
        parser_model = "gemini/gemini-2.5-flash"
    else:
        parser_model = DEFAULT_OPENROUTER_FREE_PARSER

    env_researcher = os.getenv("RESEARCH_MODEL", "").strip()
    if env_researcher:
        research_model: str | None = (
            None if env_researcher.lower() == "none" else env_researcher
        )
    elif use_paid_models and has_perplexity:
        research_model = "perplexity/sonar-pro"
    elif use_paid_models and has_openrouter:
        research_model = PAID_OPENROUTER_RESEARCHER
    elif use_paid_models and has_openai:
        research_model = "openai/gpt-4o-mini-search-preview"
    else:
        research_model = None

    return BotConfig(
        ensemble_models=ensemble,
        parser_model=parser_model,
        research_model=research_model,
        use_asknews=has_asknews,
        use_free_news=True,
        use_web_research=research_model is not None,
    )
