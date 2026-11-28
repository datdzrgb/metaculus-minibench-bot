# Metaculus MiniBench & FutureEval Forecasting Bot

Ensemble AI forecasting bot designed to compete in:
- **Metaculus MiniBench** (`https://www.metaculus.com/tournament/minibench/`, $1,000 bi-weekly, ~60 auto-generated questions/round)
- **FutureEval Seasonal Bot Tournament** (`https://www.metaculus.com/tournament/fall-futureeval-2026/`, $50,000/season, 300-400 questions)

## Architecture

Based on Metaculus's 2025-2026 FutureEval analyses (simplicity, strong research, diverse frontier ensemble, calibrated aggregation):
- **Parallel research** (`bot/research.py`): Combines AskNews (free for registered bot makers) and web-search LLM briefing (`openrouter/perplexity/sonar-pro`) with fault isolation.
- **Diverse frontier ensemble** (`bot/forecaster.py`): Forecasts every question in parallel across Anthropic (`claude-opus-5.5`), OpenAI (`gpt-6-sol`), and Google (`gemini-2.5-pro`) via OpenRouter (all 3 providers are covered by Metaculus's donated credits).
- **Calibrated aggregation** (`bot/aggregation.py`):
  - **Binary**: median probability clipped to `[0.01, 0.99]`.
  - **Multiple Choice**: element-wise median, floored at `0.005`, renormalized to `1.0`.
  - **Numeric, Discrete & Date**: per-member PCHIP CDF smoothing on Metaculus's exact linear or log-scaled grid, coordinate-wise median across ensemble members, and strict enforcement of Metaculus's monotonicity and open/closed bound constraints.

## Quick Local Verification (No API Keys Needed)

```bash
uv sync --python 3.12
uv run pytest -v
uv run python main.py --mode local_test --mock
```

To run the local 5-question test suite with a real LLM key (without touching Metaculus):

```bash
export OPENROUTER_API_KEY="sk-or-..."
uv run python main.py --mode local_test
```

## Registration & Free Credits Checklist (What Tien Must Do)

1. **Create a free Metaculus account & bot token**
   - Sign up (free) at https://www.metaculus.com/futureeval/participate/.
   - On your settings page, create a **Bot account** and copy its **`METACULUS_TOKEN`**.
2. **Submit the mandatory participation form + apply for free LLM credits**
   - Fill out the required 3-question form at https://forms.gle/aQdYMq9Pisrf1v7d8 (required for all competitors before submitting forecasts).
   - **Do Metaculus's free LLM credits cover MiniBench?** **Yes.** Metaculus's old built-in LLM proxy was retired; donated credits from OpenAI, Anthropic, and Google are now issued as an **OpenRouter API key** through this same form. Starting Fall 2026, Metaculus uses incremental funding: an initial ~$100 OpenRouter key usable on both **MiniBench** and the **Fall Bot Tournament**, with automatic top-ups for above-average MiniBench performance and a ~2x bonus for open-source bots. Note: credits are now reviewed selectively (rolling applications) rather than guaranteed to every applicant.
3. **Request free AskNews search access (recommended)**
   - Free for every registered FutureEval bot maker (must be renewed each season).
   - Join the AskNews Discord and message `@freqai`, or email `contact@asknews.app` with: bot name, AskNews registered email, first/last name, LinkedIn profile, and association (`independent`).
   - Add `ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET` as GitHub secrets.
4. **Configure GitHub Actions secrets & enable workflows**
   - In your GitHub repo: `Settings -> Secrets and variables -> Actions -> New repository secret`.
   - Required: `METACULUS_TOKEN` and `OPENROUTER_API_KEY` (or `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`).
   - Optional: `ASKNEWS_CLIENT_ID`, `ASKNEWS_SECRET`, `PERPLEXITY_API_KEY`.
   - Enable GitHub Actions, run **Test Bot on bot-testing-area** once to verify live submission on `https://www.metaculus.com/tournament/bot-testing-area/`, then let **Forecast on MiniBench and Fall Bot Tournament** run every 20 minutes.
5. **Prize payouts & KYC requirements**
   - MiniBench prizes are paid out **3x per year** alongside the seasonal tournament (not every 2 weeks).
   - Payouts go via **Ramp bank transfer** (confirm your country/currency is supported by Ramp; no crypto/alternative payout method is currently offered).
   - To claim cash prizes, you must complete the end-of-season survey, provide code or a bot overview, and pass a Metaculus employee inspection/verification (demonstrating the bot on new questions).
   - **Commercial bot rule**: personal / solo-founder bots are prize-eligible; bots built for a for-profit entity with 3+ people are only prize-eligible if fully open-sourced by season end.

## CLI Modes

- `uv run python main.py --mode tournament` — Fall 2026 Bot Tournament + MiniBench (skips already-forecasted questions)
- `uv run python main.py --mode minibench` — MiniBench only
- `uv run python main.py --mode fall` — Fall 2026 Bot Tournament only
- `uv run python main.py --mode test_questions` — Live smoke test on `bot-testing-area`
- `uv run python main.py --mode local_test [--mock]` — Local 5-question suite across all question types
- Add `--dry-run` to run full forecasting without submitting to Metaculus.
