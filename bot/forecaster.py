"""MiniBench & FutureEval ensemble forecasting bot built on forecasting-tools."""

from __future__ import annotations

import asyncio
import contextvars
import logging
from datetime import datetime, timezone
from typing import Any, Coroutine, Sequence, cast

import numpy as np
from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    PredictionAffirmed,
    PredictionTypes,
    ReasonedPrediction,
    clean_indents,
    structure_output,
)
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions

from bot.aggregation import (
    aggregate_binary,
    aggregate_multiple_choice,
    aggregate_numeric,
)
from bot.config import BotConfig, detect_default_config
from bot.prompts import (
    build_binary_prompt,
    build_date_prompt,
    build_multiple_choice_prompt,
    build_numeric_prompt,
)
from bot.research import gather_research

logger = logging.getLogger(__name__)

# Routes each parallel ensemble coroutine to its designated model cleanly.
_CURRENT_ENSEMBLE_MODEL: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_ensemble_model", default=None
)


class MiniBenchEnsembleBot(ForecastBot):
    """
    Diverse frontier-model ensemble forecaster for Metaculus MiniBench and
    the FutureEval Seasonal Bot Tournament.

    Key design choices (informed by 2025-2026 FutureEval analyses):
    - Parallel multi-source research (AskNews + web-search LLM) with fault isolation.
    - Diverse frontier ensemble (Anthropic + OpenAI + Google via OpenRouter).
    - Median aggregation for binary & multiple choice (robust to outlier hallucinations).
    - PCHIP-smoothed coordinate-wise median CDFs for numeric, discrete & date questions.
    """

    _structure_output_validation_samples = 2

    def __init__(
        self,
        *,
        config: BotConfig | None = None,
        mock_mode: bool = False,
        publish_reports_to_metaculus: bool = False,
        skip_previously_forecasted_questions: bool = True,
        folder_to_save_reports_to: str | None = None,
        extra_metadata_in_explanation: bool = True,
        **kwargs: Any,
    ) -> None:
        self.bot_config = config or detect_default_config()
        self.mock_mode = mock_mode
        self._concurrency_limiter = asyncio.Semaphore(
            self.bot_config.max_concurrent_questions
        )
        self._ensemble_llms: dict[str, GeneralLlm] = {}
        self._parser_llm: GeneralLlm | None = None

        if not mock_mode:
            for model_name in self.bot_config.ensemble_models:
                if model_name not in self._ensemble_llms:
                    self._ensemble_llms[model_name] = GeneralLlm(
                        model=model_name,
                        temperature=self.bot_config.temperature,
                        timeout=self.bot_config.timeout_seconds,
                        allowed_tries=self.bot_config.allowed_tries,
                    )
            self._parser_llm = GeneralLlm(
                model=self.bot_config.parser_model,
                temperature=0.0,
                timeout=45,
                allowed_tries=3,
            )

        llms: dict[str, str | GeneralLlm | None] | None = kwargs.pop("llms", None)
        if llms is None and not mock_mode:
            primary_model = self.bot_config.ensemble_models[0]
            llms = {
                "default": self._ensemble_llms[primary_model],
                "parser": self._parser_llm,
                "summarizer": self._parser_llm,
                "researcher": None,
            }

        super().__init__(
            research_reports_per_question=1,
            predictions_per_research_report=len(self.bot_config.ensemble_models),
            use_research_summary_to_forecast=False,
            publish_reports_to_metaculus=publish_reports_to_metaculus,
            folder_to_save_reports_to=folder_to_save_reports_to,
            skip_previously_forecasted_questions=skip_previously_forecasted_questions,
            extra_metadata_in_explanation=extra_metadata_in_explanation,
            enable_summarize_research=False,
            llms=llms,
            **kwargs,
        )

    @staticmethod
    def _is_question_fully_forecasted(question: MetaculusQuestion) -> bool:
        """
        Return True only when all required branches of a question are already forecast.
        For ConditionalQuestion, forecasting-tools marks already_forecasted=True if
        either yes OR no has a forecast; require both branches before skipping.
        """
        if isinstance(question, ConditionalQuestion):
            return bool(
                question.question_yes.already_forecasted
                and question.question_no.already_forecasted
            )
        return bool(question.already_forecasted)

    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: bool = False,
    ) -> list[Any]:
        if not self.skip_previously_forecasted_questions:
            return await super().forecast_questions(
                questions, return_exceptions=return_exceptions
            )

        filtered = [
            q for q in questions if not self._is_question_fully_forecasted(q)
        ]
        if len(filtered) != len(questions):
            logger.info(
                "Skipping %d previously forecasted questions",
                len(questions) - len(filtered),
            )

        self.skip_previously_forecasted_questions = False
        try:
            return await super().forecast_questions(
                filtered, return_exceptions=return_exceptions
            )
        finally:
            self.skip_previously_forecasted_questions = True

    def _active_model_name(self) -> str:
        return _CURRENT_ENSEMBLE_MODEL.get() or self.bot_config.ensemble_models[0]

    def _active_llm(self) -> GeneralLlm:
        model_name = self._active_model_name()
        if model_name not in self._ensemble_llms:
            self._ensemble_llms[model_name] = GeneralLlm(
                model=model_name,
                temperature=self.bot_config.temperature,
                timeout=self.bot_config.timeout_seconds,
                allowed_tries=self.bot_config.allowed_tries,
            )
        return self._ensemble_llms[model_name]

    def _get_parser_llm(self) -> GeneralLlm:
        if self._parser_llm is None:
            self._parser_llm = GeneralLlm(
                model=self.bot_config.parser_model,
                temperature=0.0,
                timeout=45,
                allowed_tries=3,
            )
        return self._parser_llm

    async def _research_and_make_predictions(
        self, question: MetaculusQuestion
    ) -> ResearchWithPredictions[PredictionTypes]:
        """Run research once, then dispatch one forecast per model in the ensemble in parallel."""
        notepad = await self._get_notepad(question)
        notepad.total_research_reports_attempted += 1
        research = await self.run_research(question)
        summary_report = ""

        async def _run_member(model_name: str) -> ReasonedPrediction[Any]:
            token = _CURRENT_ENSEMBLE_MODEL.set(model_name)
            try:
                return await self._make_prediction(question, research)
            finally:
                _CURRENT_ENSEMBLE_MODEL.reset(token)

        tasks = cast(
            list[Coroutine[Any, Any, ReasonedPrediction[Any]]],
            [_run_member(m) for m in self.bot_config.ensemble_models],
        )
        valid_predictions, errors, exception_group = (
            await self._gather_results_and_exceptions(tasks)
        )
        if errors:
            logger.warning(
                "Ensemble member errors on %s: %s", question.page_url, errors
            )
        if len(valid_predictions) == 0:
            assert exception_group, "Exception group should not be None"
            self._reraise_exception_with_prepended_message(
                exception_group,
                "All ensemble models failed while predicting",
            )

        return ResearchWithPredictions(
            research_report=research,
            summary_report=summary_report,
            errors=errors,
            predictions=valid_predictions,
        )

    async def _aggregate_predictions(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        if not predictions:
            raise ValueError("Cannot aggregate empty list of predictions")

        if isinstance(question, BinaryQuestion):
            return aggregate_binary(
                [float(p) for p in predictions],  # type: ignore[arg-type]
                clip_min=self.bot_config.binary_clip_min,
                clip_max=self.bot_config.binary_clip_max,
            )

        if isinstance(question, MultipleChoiceQuestion):
            return aggregate_multiple_choice(
                cast(list[PredictedOptionList], predictions),
                question.options,
                floor=self.bot_config.mc_floor,
            )

        if isinstance(question, (NumericQuestion, DateQuestion)):
            return aggregate_numeric(
                cast(list[NumericDistribution], predictions),
                question,
            )

        return await super()._aggregate_predictions(predictions, question)

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = await gather_research(
                question,
                self.bot_config,
                mock_mode=self.mock_mode,
            )
            logger.info("Research gathered for %s (%d chars)", question.page_url, len(research))
            return research

    ##################################### BINARY #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        model_name = self._active_model_name()
        if self.mock_mode:
            idx = self.bot_config.ensemble_models.index(model_name)
            offsets = [-0.04, 0.0, 0.05]
            base = 0.42 + offsets[idx % len(offsets)]
            pred = float(
                np.clip(base, self.bot_config.binary_clip_min, self.bot_config.binary_clip_max)
            )
            reasoning = (
                f"[{model_name}] Mock superforecaster analysis for binary question. "
                f"Probability: {pred * 100:.1f}%"
            )
            return ReasonedPrediction(prediction_value=pred, reasoning=reasoning)

        prompt = build_binary_prompt(question, research)
        reasoning = await self._active_llm().invoke(prompt)
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._resolved_question_parsing_guard()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self._get_parser_llm(),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        decimal_pred = float(
            np.clip(
                binary_prediction.prediction_in_decimal,
                self.bot_config.binary_clip_min,
                self.bot_config.binary_clip_max,
            )
        )
        return ReasonedPrediction(
            prediction_value=decimal_pred,
            reasoning=f"### Model: {model_name}\n\n{reasoning}",
        )

    ##################################### MULTIPLE CHOICE #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        model_name = self._active_model_name()
        if self.mock_mode:
            idx = self.bot_config.ensemble_models.index(model_name)
            n = len(question.options)
            weights = np.array([1.0 + 0.15 * ((i + idx) % n) for i in range(n)], dtype=float)
            probs = weights / float(np.sum(weights))
            pred = PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name=opt, probability=float(p))
                    for opt, p in zip(question.options, probs, strict=True)
                ]
            )
            reasoning = f"[{model_name}] Mock superforecaster analysis for multiple-choice question."
            return ReasonedPrediction(prediction_value=pred, reasoning=reasoning)

        prompt = build_multiple_choice_prompt(question, research)
        reasoning = await self._active_llm().invoke(prompt)
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}
            The text may be relying on slightly different option names; map them cleanly to the exact names above.
            {self._resolved_question_parsing_guard()}
            """
        )
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self._get_parser_llm(),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list,
            reasoning=f"### Model: {model_name}\n\n{reasoning}",
        )

    ##################################### NUMERIC & DISCRETE #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        model_name = self._active_model_name()
        if self.mock_mode:
            idx = self.bot_config.ensemble_models.index(model_name)
            shift = (-0.04 + 0.04 * (idx % 3))
            lower = float(question.lower_bound)
            upper = float(question.upper_bound)
            span = upper - lower
            quantiles = [0.10, 0.20, 0.40, 0.60, 0.80, 0.90]
            fracs = [0.22, 0.32, 0.45, 0.56, 0.68, 0.78]
            percentiles = [
                Percentile(
                    percentile=q,
                    value=lower + span * float(np.clip(f + shift, 0.05, 0.95)),
                )
                for q, f in zip(quantiles, fracs, strict=True)
            ]
            prediction = NumericDistribution.from_question(
                percentiles, question, standardize_cdf=True
            )
            return ReasonedPrediction(
                prediction_value=prediction,
                reasoning=f"[{model_name}] Mock superforecaster analysis for numeric question.",
            )

        prompt = build_numeric_prompt(question, research)
        reasoning = await self._active_llm().invoke(prompt)
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question:
            "{question.question_text}".
            {self._single_distribution_parsing_guard(question)}
            {self._resolved_question_parsing_guard()}
            - Express all values in these exact units: {question.unit_of_measure}
            - Convert any scientific notation into plain numbers.
            - If percentiles are not explicitly given, indicate that the answer is not explicitly given.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self._get_parser_llm(),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        prediction = NumericDistribution.from_question(
            percentile_list, question, standardize_cdf=True
        )
        return ReasonedPrediction(
            prediction_value=prediction,
            reasoning=f"### Model: {model_name}\n\n{reasoning}",
        )

    ##################################### DATE #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        model_name = self._active_model_name()
        if self.mock_mode:
            idx = self.bot_config.ensemble_models.index(model_name)
            shift = (-0.03 + 0.03 * (idx % 3))
            lower = float(question.lower_bound.timestamp())
            upper = float(question.upper_bound.timestamp())
            span = upper - lower
            quantiles = [0.10, 0.20, 0.40, 0.60, 0.80, 0.90]
            fracs = [0.22, 0.34, 0.46, 0.58, 0.70, 0.82]
            percentiles = [
                Percentile(
                    percentile=q,
                    value=lower + span * float(np.clip(f + shift, 0.05, 0.95)),
                )
                for q, f in zip(quantiles, fracs, strict=True)
            ]
            prediction = NumericDistribution.from_question(
                percentiles, question, standardize_cdf=True
            )
            return ReasonedPrediction(
                prediction_value=prediction,
                reasoning=f"[{model_name}] Mock superforecaster analysis for date question.",
            )

        prompt = build_date_prompt(question, research)
        reasoning = await self._active_llm().invoke(prompt)
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question:
            "{question.question_text}".
            {self._single_distribution_parsing_guard(question)}
            {self._resolved_question_parsing_guard()}
            - Format dates as valid ISO datetime strings (assume midnight UTC if no hour is given).
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self._get_parser_llm(),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        percentile_list = [
            Percentile(percentile=p.percentile, value=p.value.timestamp())
            for p in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(
            percentile_list, question, standardize_cdf=True
        )
        return ReasonedPrediction(
            prediction_value=prediction,
            reasoning=f"### Model: {model_name}\n\n{reasoning}",
        )

    ##################################### CONDITIONAL #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._conditional_subforecast(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._conditional_subforecast(
            question.child, full_research, "child"
        )
        yes_info, full_research = await self._conditional_subforecast(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._conditional_subforecast(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
            """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore[arg-type]
            child=child_info.prediction_value,  # type: ignore[arg-type]
            prediction_yes=yes_info.prediction_value,  # type: ignore[arg-type]
            prediction_no=no_info.prediction_value,  # type: ignore[arg-type]
        )
        return ReasonedPrediction(
            reasoning=full_reasoning,
            prediction_value=full_prediction,
        )

    async def _conditional_subforecast(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ("parent", "child")
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            previous_forecast = previous_forecasts[-1]
            now_utc = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > now_utc
            ):
                reused_value: PredictionTypes | None = None
                if isinstance(previous_forecast, BinaryPrediction):
                    reused_value = float(previous_forecast.prediction_in_decimal)
                elif isinstance(previous_forecast, NumericDistribution):
                    if (
                        isinstance(question, (NumericQuestion, DateQuestion))
                        and question.cdf_size is not None
                        and previous_forecast.cdf_size != question.cdf_size
                    ):
                        reused_value = previous_forecast.model_copy(
                            update={"cdf_size": question.cdf_size}
                        )
                    else:
                        reused_value = previous_forecast
                elif isinstance(previous_forecast, PredictedOptionList):
                    reused_value = previous_forecast

                if reused_value is not None:
                    pretty_val = DataOrganizer.get_readable_prediction(reused_value)
                    appended = clean_indents(
                        f"""
                        {research}
                        ---
                        ## {question_type.title()} Question Context
                        Previous forecast for {question_type}: {pretty_val}
                        (Do NOT re-forecast the {question_type} question; use this only as context.)
                        """
                    )
                    return (
                        ReasonedPrediction(
                            prediction_value=reused_value,
                            reasoning=f"Reused existing forecast at {pretty_val}.",
                        ),
                        appended,
                    )
        info = await self._make_prediction(question, research)
        appended = clean_indents(
            f"""
            {research}
            ---
            ## {question_type.title()} Question Context
            Previous forecast for {question_type}: {DataOrganizer.get_readable_prediction(info.prediction_value)}
            (Do NOT re-forecast the {question_type} question; use this only as context.)
            """
        )
        return info, appended  # type: ignore[return-value]

    @staticmethod
    def _resolved_question_parsing_guard() -> str:
        return (
            "- If the text concludes that the question has already resolved in the past, "
            "do NOT return a parsed output; indicate that the answer is not explicitly given."
        )

    @staticmethod
    def _single_distribution_parsing_guard(
        question: NumericQuestion | DateQuestion,
    ) -> str:
        msg = (
            "- Return exactly ONE distribution: the single final percentile distribution "
            "answering the question stated above. Never merge multiple distributions."
        )
        if question.group_question_option is not None:
            msg += (
                f'\n- This subquestion is specifically about "{question.group_question_option}". '
                f'Return only the distribution for "{question.group_question_option}".'
            )
        return msg
