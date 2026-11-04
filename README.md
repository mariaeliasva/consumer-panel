# Synthetic Consumer Panel

**Can AI predict how real consumers feel?**

Final project for Applied Generative AI (Columbia SPS).
Team: Victoria Holdsworth, Sophie Hajjar, Maria Elias, Afeefah Moazzam.

## What this project does

Companies are starting to use "synthetic consumers" (LLM-simulated survey respondents) for market research, but there is little evidence that they reflect real people. We build a panel of LLM-simulated consumers and test whether it tracks real U.S. consumer sentiment, measured by the University of Michigan Index of Consumer Sentiment (ICS).

Each persona has a demographic profile, reads a summary of that month's economic news (with no date, so the model cannot recall past results), and answers the 5 questions that make up the Michigan index. We then compute the index the same way Michigan does and compare it with the real value.

## Current status

- [x] **Mini version** (`panel_mini.py`): 20 hand-made personas, one month, hand-written news summary
- [ ] Personas sampled and weighted from Census data (ACS PUMS)
- [ ] Monthly news retrieved from GDELT
- [ ] LangGraph pipeline with a critic ("devil's advocate") agent
- [ ] Evaluation across many months: baselines, error, correlation, direction of change, segments, counterfactual news test
- [ ] FastAPI service in Docker
- [ ] Clickable app prototype with saved example scenarios

## First result

| Month | Synthetic ICS | Real ICS | Difference |
|---|---|---|---|
| April 2025 | 10.1 | 52.2 | −42.1 |

The synthetic panel captured the direction (strong pessimism) but heavily **overreacted** to negative news. Most personas answered "worse" or "bad" to every question.

## Setup

1. Install [uv](https://docs.astral.sh/uv/).
2. Clone the repo and install dependencies:
   ```bash
   uv sync
   ```
3. Create a `.env` file in the project folder with your Anthropic API key (this file is in `.gitignore` and must never be committed):
   ```
   ANTHROPIC_API_KEY=your-key-here
   ```

## Run the mini panel

```bash
uv run python panel_mini.py
```

To test another month, edit `MONTH`, `REAL_INDEX` and `NEWS_SUMMARY` at the top of `panel_mini.py`. All answers are saved in `outputs/` so results can be re-analyzed without new API calls.

## Data sources

- [University of Michigan Surveys of Consumers](https://data.sca.isr.umich.edu/): real monthly index (ground truth)
- [Census ACS PUMS](https://www.census.gov/programs-surveys/acs/microdata.html): demographic profiles for personas
- [GDELT](https://gdeltproject.org/): dated news articles
- [FRED](https://fred.stlouisfed.org/): economic data for the baseline model