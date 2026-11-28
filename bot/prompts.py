"""Superforecaster prompts for research and all Metaculus question types."""

from __future__ import annotations

from datetime import datetime, timezone

from forecasting_tools import (
    BinaryQuestion,
    DateQuestion,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
    clean_indents,
)


def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _conditional_disclaimer(question: MetaculusQuestion) -> str:
    if getattr(question, "conditional_type", None) not in ("yes", "no"):
        return ""
    return clean_indents(
        """
        This is a conditional question with a parent and child. Forecast ONLY the
        CHILD question, conditioning on the stated resolution of the parent question.
        Do not re-forecast the parent question.
        """
    )


def _bound_messages(question: NumericQuestion | DateQuestion) -> tuple[str, str]:
    if isinstance(question, NumericQuestion):
        upper_val = (
            question.nominal_upper_bound
            if question.nominal_upper_bound is not None
            else question.upper_bound
        )
        lower_val = (
            question.nominal_lower_bound
            if question.nominal_lower_bound is not None
            else question.lower_bound
        )
        unit = f" {question.unit_of_measure}" if question.unit_of_measure else ""
    else:
        upper_val = question.upper_bound.date().isoformat()
        lower_val = question.lower_bound.date().isoformat()
        unit = ""

    if question.open_upper_bound:
        upper_msg = (
            f"Upper bound is OPEN at {upper_val}{unit} "
            "(values above this are possible and receive tail mass)."
        )
    else:
        upper_msg = (
            f"Upper bound is CLOSED at {upper_val}{unit} "
            "(the outcome CANNOT exceed this value)."
        )

    if question.open_lower_bound:
        lower_msg = (
            f"Lower bound is OPEN at {lower_val}{unit} "
            "(values below this are possible and receive tail mass)."
        )
    else:
        lower_msg = (
            f"Lower bound is CLOSED at {lower_val}{unit} "
            "(the outcome CANNOT be below this value)."
        )
    return upper_msg, lower_msg


def build_web_research_prompt(question: MetaculusQuestion) -> str:
    return clean_indents(
        f"""
        You are a research assistant for a calibrated superforecaster.
        Today is {_today_str()} (UTC).

        Gather the most relevant, up-to-date facts, base rates, official data,
        recent news, and any prediction-market or expert consensus relevant to
        the forecasting question below.

        Rules:
        - Do NOT make a forecast yourself.
        - Report exact numbers, dates, and source names where available.
        - Clearly distinguish confirmed facts from rumors or estimates.
        - Check the exact resolution source and criteria so nothing is missed.
        - Keep the briefing concise (under 600 words), structured by bullet points.

        Question:
        {question.question_text}

        Resolution criteria:
        {question.resolution_criteria}

        Fine print:
        {question.fine_print}
        """
    )


def build_binary_prompt(question: BinaryQuestion, research: str) -> str:
    return clean_indents(
        f"""
        You are a calibrated superforecaster competing in a strict proper-scoring-rule tournament.
        Today is {_today_str()} (UTC).

        Question:
        {question.question_text}

        Background:
        {question.background_info}

        Resolution criteria (note: these have NOT yet been satisfied unless explicitly stated):
        {question.resolution_criteria}

        Fine print:
        {question.fine_print}

        Research briefing:
        {research or "No external research available."}

        Before giving your probability, reason concisely through:
        1. Time remaining until resolution and exact resolution source/edge cases.
        2. Outside view / historical base rate for this class of event.
        3. Inside view: key recent evidence that shifts the probability up or down.
        4. Strongest case for No and strongest case for Yes.
        5. Calibration check: avoid overconfidence on short-horizon or noisy events; put meaningful weight on the status quo when little time remains.
        {_conditional_disclaimer(question)}

        End your response with exactly one final line:
        Probability: ZZ%
        where ZZ is a number between 1 and 99.
        """
    )


def build_multiple_choice_prompt(
    question: MultipleChoiceQuestion, research: str
) -> str:
    return clean_indents(
        f"""
        You are a calibrated superforecaster competing in a strict proper-scoring-rule tournament.
        Today is {_today_str()} (UTC).

        Question:
        {question.question_text}

        Options (in exact order):
        {question.options}

        Background:
        {question.background_info}

        Resolution criteria (not yet satisfied):
        {question.resolution_criteria}

        Fine print:
        {question.fine_print}

        Research briefing:
        {research or "No external research available."}

        Before giving probabilities, reason concisely through:
        1. Time remaining until resolution and exact resolution criteria.
        2. Base rate / status quo across the listed options.
        3. Inside view: specific evidence favoring or disfavoring each option.
        4. Calibration check: never assign 0% to any plausible option; ensure all probabilities sum to 100%.
        {_conditional_disclaimer(question)}

        End your response with each option in the EXACT order and spelling given above:
        Option_A: XX%
        Option_B: YY%
        ...
        (Percentages must sum to 100%.)
        """
    )


def build_numeric_prompt(question: NumericQuestion, research: str) -> str:
    upper_msg, lower_msg = _bound_messages(question)
    unit_note = (
        f"All values MUST be in these exact units: {question.unit_of_measure}."
        if question.unit_of_measure
        else "Match the exact scale/units specified in the question."
    )
    return clean_indents(
        f"""
        You are a calibrated superforecaster competing in a strict proper-scoring-rule tournament.
        Today is {_today_str()} (UTC).

        Question:
        {question.question_text}

        Background:
        {question.background_info}

        Resolution criteria (not yet satisfied):
        {question.resolution_criteria}

        Fine print:
        {question.fine_print}

        Research briefing:
        {research or "No external research available."}

        Bounds & Units:
        - {lower_msg}
        - {upper_msg}
        - {unit_note}
        - Do NOT use scientific notation. Write plain numbers only.

        Before giving your distribution, reason concisely through:
        1. Time remaining until resolution and current/latest observed value.
        2. Historical trend, volatility, and base-rate range over a similar horizon.
        3. Expert/market expectations and upcoming catalysts.
        4. Plausible low-tail scenario (P10) and high-tail scenario (P90).
        5. Calibration check: set wide enough 10th-90th intervals to account for unknown unknowns; values must be strictly increasing from P10 to P90.
        {_conditional_disclaimer(question)}

        End your response with ONLY ONE final percentile block in this exact format:
        Percentile 10: XX
        Percentile 20: XX
        Percentile 40: XX
        Percentile 60: XX
        Percentile 80: XX
        Percentile 90: XX
        """
    )


def build_date_prompt(question: DateQuestion, research: str) -> str:
    upper_msg, lower_msg = _bound_messages(question)
    return clean_indents(
        f"""
        You are a calibrated superforecaster competing in a strict proper-scoring-rule tournament.
        Today is {_today_str()} (UTC).

        Question:
        {question.question_text}

        Background:
        {question.background_info}

        Resolution criteria (not yet satisfied):
        {question.resolution_criteria}

        Fine print:
        {question.fine_print}

        Research briefing:
        {research or "No external research available."}

        Bounds & Format:
        - {lower_msg}
        - {upper_msg}
        - Express every percentile as a date in YYYY-MM-DD format (or YYYY-MM-DDTHH:MM:SSZ if hours matter).
        - Dates MUST be strictly chronological from Percentile 10 (earliest) to Percentile 90 (latest).

        Before giving your distribution, reason concisely through:
        1. Current status and known milestones/deadlines.
        2. Base rate for delays or early completion in similar events.
        3. Plausible early scenario (P10) and late scenario (P90).
        {_conditional_disclaimer(question)}

        End your response with ONLY ONE final percentile block:
        Percentile 10: YYYY-MM-DD
        Percentile 20: YYYY-MM-DD
        Percentile 40: YYYY-MM-DD
        Percentile 60: YYYY-MM-DD
        Percentile 80: YYYY-MM-DD
        Percentile 90: YYYY-MM-DD
        """
    )
