"""Parallel multi-source research pipeline with graceful degradation."""

from __future__ import annotations

import asyncio
import logging
import time
import urllib.parse
import weakref
import xml.etree.ElementTree as ET

import requests
from forecasting_tools import AskNewsSearcher, GeneralLlm, MetaculusQuestion

from bot.config import BotConfig
from bot.helpers import is_real_env
from bot.prompts import build_web_research_prompt

logger = logging.getLogger(__name__)

# Free AskNews tier allows 1 request per 10 seconds. Serialize AskNews calls
# across concurrent questions and enforce spacing between consecutive searches.
_ASKNEWS_COOLDOWN_SECONDS = 10.5
_ASKNEWS_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)
_LAST_ASKNEWS_FINISH: float = 0.0


def _get_asknews_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _ASKNEWS_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _ASKNEWS_LOCKS[loop] = lock
    return lock


async def _fetch_asknews(question: MetaculusQuestion) -> str:
    global _LAST_ASKNEWS_FINISH
    try:
        async with _get_asknews_lock():
            elapsed = time.monotonic() - _LAST_ASKNEWS_FINISH
            if _LAST_ASKNEWS_FINISH > 0.0 and elapsed < _ASKNEWS_COOLDOWN_SECONDS:
                await asyncio.sleep(_ASKNEWS_COOLDOWN_SECONDS - elapsed)
            try:
                searcher = AskNewsSearcher()
                result = await searcher.get_formatted_news_async(question.question_text)
                return result.strip() if result else ""
            finally:
                _LAST_ASKNEWS_FINISH = time.monotonic()
    except Exception as exc:
        logger.warning("AskNews research failed for %s: %s", question.page_url, exc)
        return ""


async def _fetch_web_llm(question: MetaculusQuestion, model_name: str, timeout: int) -> str:
    try:
        llm = GeneralLlm(
            model=model_name,
            temperature=0.1,
            timeout=timeout,
            allowed_tries=2,
        )
        prompt = build_web_research_prompt(question)
        result = await llm.invoke(prompt)
        return result.strip() if result else ""
    except Exception as exc:
        logger.warning(
            "Web research (%s) failed for %s: %s", model_name, question.page_url, exc
        )
        return ""


def _parse_google_news_rss(xml_text: str, *, max_items: int = 8) -> str:
    """Parse Google News RSS XML into a compact bullet list of recent headlines."""
    root = ET.fromstring(xml_text)
    lines: list[str] = []
    for item in root.findall("./channel/item")[:max_items]:
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        source = (item.findtext("source") or "").strip()
        if not title:
            continue
        meta = " | ".join(part for part in (source, pub_date) if part)
        lines.append(f"- {title}" + (f" ({meta})" if meta else ""))
    return "\n".join(lines)


def _fetch_free_news_sync(query: str) -> str:
    encoded = urllib.parse.quote_plus(query[:200])
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    resp = requests.get(
        url,
        timeout=15,
        headers={"User-Agent": "metaculus-minibench-bot/0.1"},
    )
    resp.raise_for_status()
    return _parse_google_news_rss(resp.text)


async def _fetch_free_news(question: MetaculusQuestion) -> str:
    try:
        return await asyncio.to_thread(_fetch_free_news_sync, question.question_text)
    except Exception as exc:
        logger.warning(
            "Free Google News RSS research failed for %s: %s", question.page_url, exc
        )
        return ""


async def gather_research(
    question: MetaculusQuestion,
    config: BotConfig,
    *,
    mock_mode: bool = False,
) -> str:
    """
    Gather research in parallel from all configured sources (AskNews + web-search LLM).
    Failures in individual sources are logged and isolated so forecasting still proceeds.
    """
    if mock_mode:
        return (
            "### Mock Research Briefing\n"
            f"- Question: {question.question_text}\n"
            "- Historical base rate and current status quo considered.\n"
            "- No unexpected resolution triggers observed as of today."
        )

    tasks: list[tuple[str, asyncio.Future[str] | asyncio.Task[str]]] = []

    if config.use_free_news:
        tasks.append(
            ("Google News RSS Headlines", asyncio.create_task(_fetch_free_news(question)))
        )

    has_asknews = (
        (is_real_env("ASKNEWS_CLIENT_ID") and is_real_env("ASKNEWS_SECRET"))
        or is_real_env("ASKNEWS_API_KEY")
    )
    if config.use_asknews and has_asknews:
        tasks.append(("AskNews Briefing", asyncio.create_task(_fetch_asknews(question))))

    if config.use_web_research and config.research_model:
        tasks.append(
            (
                f"Web Research ({config.research_model})",
                asyncio.create_task(
                    _fetch_web_llm(
                        question, config.research_model, config.timeout_seconds
                    )
                ),
            )
        )

    if not tasks:
        return "No external search provider configured; forecasting from question context and model knowledge."

    results = await asyncio.gather(*(t for _, t in tasks), return_exceptions=True)

    sections: list[str] = []
    for (label, _), res in zip(tasks, results, strict=True):
        if isinstance(res, BaseException):
            logger.warning("Research source %s raised: %s", label, res)
            continue
        if res:
            sections.append(f"### {label}\n{res}")

    if not sections:
        return "External research returned no results; forecasting from question context and model knowledge."

    return "\n\n---\n\n".join(sections)
