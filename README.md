# Synthetic Consumer Panel

**Can AI predict how real consumers feel?**

Final project for Applied Generative AI (Columbia SPS).
Team: Victoria Holdsworth, Sophie Hajjar, Maria Elias.

**▶ Live demo:** https://claude.ai/artifact/MYcksgzJcTd6QqfAZXNgTh

## What this project does

Companies are starting to use "synthetic consumers" (LLM-simulated survey respondents) for market research, but there is little evidence that they reflect real people. We build a panel of LLM-simulated consumers and test whether it tracks real U.S. consumer sentiment, measured by the University of Michigan Index of Consumer Sentiment (ICS).

Each persona has a profile (age, income, region, job, education, political identity, how closely they follow economic news, recent personal finances, home and investments). It reads a summary of that month's economic news **with no date**, so the model cannot recall the real result, and answers the 5 questions that make up the Michigan index. We compute the index the same way Michigan does (each score = % favorable − % unfavorable + 100; ICS = sum / 6.7558 + 2) and compare it with the real value.

This is **not sentiment analysis**: we don't classify existing text, we simulate how a population would answer a survey under given conditions. The Michigan index gives us ground truth to validate the method before applying it to business questions.

## How it works

```
news summary (no date) ─┐
                        ├─> persona answers (Claude) ─> LLM-as-judge ─> realistic? ─> yes ─> ICS
persona profile ────────┘                                    │
                                                             └─ no ─> answer again with feedback (max 1 retry)
```

The answer → judge → retry loop is built with **LangGraph** (`panel_graph.py`). The judge works like a **reward model in RLHF**: it scores how realistic each answer is for that person (1–5). It never sees the real Michigan index, so it cannot leak the result.

## Project files

| File | What it does |
|---|---|
| `panel_mini.py` | Personas, the 5 Michigan questions, monthly news, prompt, ICS formula. Runs the panel without the judge |
| `panel_graph.py` | LangGraph pipeline: persona answers → LLM-as-judge → retry if unrealistic. `run_panel(month)` is reused by the API |
| `api.py` | FastAPI service: `/months`, `/results/{month}` (saved runs, free) and `/simulate` (live run) |
| `diversity.py` | Embedding-based metric of how similar the personas sound (mode collapse) |
| `Dockerfile`, `.dockerignore` | Container for the API. The API key is never copied into the image |
| `outputs/` | Every answer from every run, so results can be re-analyzed without new API calls |

## Results

Real Michigan ICS: **April 2025 = 52.2** (tariff shock, a bad month) and **December 2024 = 74.0** (steady growth, a good month).

| Version | Month | Synthetic ICS | Real | Error |
|---|---|---|---|---|
| v1 prompt | April 2025 | 10.1 | 52.2 | −42.1 |
| v2 prompt (3 runs) | April 2025 | 50.6 (49.4–51.6) | 52.2 | −1.6 |
| v2 prompt (4 runs), held-out month | December 2024 | 80.8 (77.5–83.4) | 74.0 | +6.8 |
| v2 + LLM-as-judge | April 2025 | 53.8 | 52.2 | +1.6 |
| v2 + LLM-as-judge (2 runs) | December 2024 | 80.5, 81.9 | 74.0 | +7.2 |

### What we learned

1. **One line of the prompt caused the overreaction.** v1 told personas *"Do not try to be balanced or neutral on purpose"*. Almost every persona answered "worse" or "bad" to every question. v2 removed that line, added political identity, news attention, recent finances and assets, and told personas to judge mainly by their own lives. The April error dropped from −42 to under 2 points.
2. **December is the honest test.** The v2 prompt was tuned while looking at April, so April's near-perfect score could be overfitting, a form of **reward hacking**. December was never used for tuning. There the panel follows the right direction (much more optimistic than April) but overshoots: +6.8 points.
3. **Political identity emerged on its own.** In December, Republican personas were more optimistic about the national economy and Democrats more uncertain, matching the partisan split Michigan reported after the election. Nothing in the prompt said which way each party should lean.
4. **A per-answer judge can't fix population-level bias.** The LLM-as-judge rated answers as realistic (about 3.9/5) and asked for **0 retries** in both months, so the index did not change. Each answer on its own is plausible; the bias is in the panel as a whole. Tuning the judge until December hits 74 would be reward hacking against a number we already know.

### Diversity of the panel (embeddings)

Each persona's written reasoning is turned into a sentence embedding (`all-MiniLM-L6-v2`). We average the cosine similarity between every pair of personas: 1.0 means everyone says the same thing.

| Run | Avg. similarity | Distinct answer patterns |
|---|---|---|
| April 2025, prompt v1 | 0.814 | 7 of 20 |
| April 2025, prompt v2 | 0.625 | 8 of 20 |
| April 2025, v2 + judge | 0.625 | 8 of 20 |
| December 2024, v2 + judge | 0.597 | 13 of 20 |

v1 personas sounded nearly identical ("grocery and egg prices…" in almost every answer). v2 made their voices clearly more diverse. Their answer choices stayed concentrated, though: in April, almost everyone picked "uncertain" for the five-year question.

## Limitations

- Only 20 hand-made personas, so each one moves a question score by 5 points, and segments are tiny.
- Two months tested. News summaries were written by hand.
- Results vary between runs (December: 77.5 to 83.4).
- The five-year question (BUS5) is almost always "uncertain", and the big-purchase question (DUR) is too negative in both months.

## Next steps

- Sample hundreds of personas from real demographic data (Census ACS or Michigan microdata).
- Retrieve real monthly headlines (e.g. GDELT) instead of hand-written summaries.
- A population-level critic that compares the panel's answer mix with typical survey distributions.
- A "your business" mode: describe a business and target customer, get a custom panel.

## Setup

1. Install [uv](https://docs.astral.sh/uv/) and [Docker Desktop](https://www.docker.com/products/docker-desktop/).
2. Clone the repo and install dependencies:
   ```bash
   uv sync
   ```
3. Create a `.env` file in the project folder with your Anthropic API key. This file is in `.gitignore` and `.dockerignore` and must never be committed:
   ```
   ANTHROPIC_API_KEY=your-key-here
   ```

## Run

Pick the month with `MONTH` at the top of `panel_mini.py` (`"2025-04"` or `"2024-12"`).

```bash
uv run python panel_mini.py        # panel without the judge
uv run python panel_graph.py       # panel + LLM-as-judge (LangGraph)
uv run --with sentence-transformers python diversity.py   # diversity metric
```

### API

```bash
uv run fastapi dev api.py
```
Open http://127.0.0.1:8000/docs. `/results/{month}` returns the saved run instantly; `/simulate` runs the whole panel live (1–4 minutes, uses API credits).

### Docker

```bash
docker build -t consumer-panel .
docker run --env-file .env -p 8000:80 consumer-panel
```
Then open http://127.0.0.1:8000/docs.

## Related work

- **Aaru** and **Synthetic Users**: startups that simulate consumers with AI agents for market research.
- **"Silicon sampling"** (Argyle et al., 2023): using LLMs to simulate survey respondents.
- **Bisbee et al. (2024)**, "Synthetic Replacements for Human Survey Data? The Perils of Large Language Models": prompting alone gives unreliable survey distributions.
- **Suh et al. (2025)**, "Language Model Fine-Tuning on Scaled Survey Data for Predicting Distributions of Public Opinions" (SubPOP): fine-tuning on real survey data reduces the gap with human responses.

## Data sources

- [University of Michigan Surveys of Consumers](https://data.sca.isr.umich.edu/): real monthly index (ground truth)
- [Census ACS PUMS](https://www.census.gov/programs-surveys/acs/microdata.html): demographic profiles for personas (next step)
- [GDELT](https://gdeltproject.org/): dated news articles (next step)

## Scaling up: 200 representative personas

To check whether the method holds beyond 20 hand-written personas, `generate_personas.py` builds 200 personas whose age, region, party and income band are sampled from real U.S. shares (Census, Gallup 2024, Fed SHED 2023). Claude then fills in occupation, education and finances, and `panel_scaled.py` runs the same LangGraph panel (answer → judge → retry) on all 200.

| Month | 20 personas | 200 personas | Real ICS |
|---|---|---|---|
| April 2025 (tuned) | 50.6 (−1.6) | 50.3 (−1.9) | 52.2 |
| December 2024 (held-out test) | 80.8 (+6.8) | 77.6 (+3.6) | 74.0 |

**Takeaway:** a larger, more representative panel cut the held-out error roughly in half, while April stayed accurate. The judge again requested 0 retries (avg ≈ 3.9/5), which confirms it checks individual realism, not population-level bias.

Run it:
```
uv run python generate_personas.py
uv run python panel_scaled.py 2025-04
uv run python panel_scaled.py 2024-12
```
