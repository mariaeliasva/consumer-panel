"""Synthetic Consumer Panel – mini version (one month, 20 personas).

Each persona reads a news summary (with no date) and answers the 5 questions
of the University of Michigan Index of Consumer Sentiment. We then compute the
index the same way Michigan does and compare it with the real value.

Run:
    uv run python panel_mini.py
"""
import json
import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file
client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

MODEL = "claude-haiku-5-5"  # cheap and fast for testing
MONTH = "2025-04"           # the month you are testing (only used for file names)
REAL_INDEX = 52.2           # put the real Michigan ICS value for MONTH here, e.g. 52.2

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. News summary for the month (write it by hand for now; GDELT comes later).
#    Do NOT mention the month or the year, so the model cannot "remember" results.
# ---------------------------------------------------------------------------
NEWS_SUMMARY = """
- The government announced sweeping new tariffs on imports from most countries,
  including very high tariffs on goods from China.
- Stock markets fell sharply for several days, then partly recovered after some
  tariffs were paused.
- Economists warned that tariffs could raise prices on cars, electronics,
  clothing and groceries, and increased their forecasts of a recession.
- Many businesses said they were delaying hiring and investment because of
  uncertainty about trade policy.
- Egg and grocery prices remained high, and many households worried about
  their budgets.
"""

# ---------------------------------------------------------------------------
# 2. Personas (20 hand-made, varied profiles; Census data comes later)
# ---------------------------------------------------------------------------
PERSONAS = [
    {"age": 22, "income": 28000, "region": "West", "occupation": "barista", "education": "some college"},
    {"age": 27, "income": 65000, "region": "Northeast", "occupation": "software developer", "education": "bachelor's"},
    {"age": 31, "income": 42000, "region": "South", "occupation": "retail store manager", "education": "high school"},
    {"age": 35, "income": 95000, "region": "Midwest", "occupation": "nurse", "education": "bachelor's"},
    {"age": 38, "income": 31000, "region": "South", "occupation": "warehouse worker", "education": "high school"},
    {"age": 41, "income": 140000, "region": "West", "occupation": "marketing director", "education": "master's"},
    {"age": 44, "income": 52000, "region": "Midwest", "occupation": "truck driver", "education": "high school"},
    {"age": 47, "income": 78000, "region": "Northeast", "occupation": "public school teacher", "education": "master's"},
    {"age": 50, "income": 36000, "region": "South", "occupation": "home health aide", "education": "high school"},
    {"age": 53, "income": 210000, "region": "Northeast", "occupation": "lawyer", "education": "professional degree"},
    {"age": 56, "income": 60000, "region": "West", "occupation": "electrician", "education": "trade school"},
    {"age": 59, "income": 47000, "region": "Midwest", "occupation": "factory supervisor", "education": "high school"},
    {"age": 62, "income": 88000, "region": "South", "occupation": "accountant", "education": "bachelor's"},
    {"age": 65, "income": 30000, "region": "Midwest", "occupation": "retired (Social Security)", "education": "high school"},
    {"age": 68, "income": 72000, "region": "West", "occupation": "retired engineer", "education": "bachelor's"},
    {"age": 71, "income": 25000, "region": "South", "occupation": "retired cashier", "education": "high school"},
    {"age": 74, "income": 110000, "region": "Northeast", "occupation": "retired physician", "education": "professional degree"},
    {"age": 25, "income": 19000, "region": "Northeast", "occupation": "part-time student worker", "education": "some college"},
    {"age": 33, "income": 58000, "region": "West", "occupation": "small business owner (restaurant)", "education": "some college"},
    {"age": 46, "income": 0, "region": "South", "occupation": "unemployed, looking for work", "education": "high school"},
]

# ---------------------------------------------------------------------------
# 3. The 5 Michigan ICS questions and their answer options
#    (favorable, neutral, unfavorable)
# ---------------------------------------------------------------------------
QUESTIONS = {
    "PAGO": ("Would you say that you (and your family) are better off or worse off "
             "financially than you were a year ago?", ["better", "same", "worse"]),
    "PEXP": ("Now looking ahead, do you think that a year from now you (and your family) "
             "will be better off financially, or worse off, or just about the same as now?",
             ["better", "same", "worse"]),
    "BUS12": ("Now turning to business conditions in the country as a whole, do you think "
              "that during the next twelve months we'll have good times financially, or bad "
              "times, or what?", ["good", "uncertain", "bad"]),
    "BUS5": ("Looking ahead, which would you say is more likely: that in the country as a "
             "whole we'll have continuous good times during the next five years or so, or "
             "that we will have periods of widespread unemployment or depression, or what?",
             ["good", "uncertain", "bad"]),
    "DUR": ("About the big things people buy for their homes, such as furniture, a "
            "refrigerator, stove, television, and things like that. Generally speaking, do "
            "you think now is a good or a bad time for people to buy major household items?",
            ["good", "uncertain", "bad"]),
}


def build_prompt(persona: dict) -> str:
    income = "no income right now" if persona["income"] == 0 else f"${persona['income']:,} a year"
    questions_text = "\n".join(
        f'{code}: {text} (answer with one of: {", ".join(options)})'
        for code, (text, options) in QUESTIONS.items()
    )
    return f"""You are a survey respondent in the United States. Answer as this person would,
based on their life situation and the recent news below. Do not try to be balanced or
neutral on purpose: answer honestly, as this person.

Your profile:
- Age: {persona['age']}
- Household income: {income}
- Region: {persona['region']}
- Occupation: {persona['occupation']}
- Education: {persona['education']}

Recent economic news you have heard about:
{NEWS_SUMMARY}

Answer these survey questions:
{questions_text}

Respond ONLY with a JSON object, with no other text, in this format:
{{"PAGO": "...", "PEXP": "...", "BUS12": "...", "BUS5": "...", "DUR": "...",
  "reasoning": "one or two sentences explaining your answers"}}"""


def ask_persona(persona: dict) -> dict:
    message = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        messages=[{"role": "user", "content": build_prompt(persona)}],
    )
    # The model may return a "thinking" block first; keep only the text blocks
    text = "".join(block.text for block in message.content if block.type == "text").strip()
    start, end = text.find("{"), text.rfind("}") + 1  # keep only the JSON part
    return json.loads(text[start:end])


def compute_ics(responses: list[dict]) -> tuple[float, dict]:
    """Michigan formula: each question's score = % favorable - % unfavorable + 100.
    ICS = (sum of the 5 scores) / 6.7558 + 2.0"""
    scores = {}
    n = len(responses)
    for code, (_, options) in QUESTIONS.items():
        favorable, _, unfavorable = options
        pct_fav = 100 * sum(r.get(code) == favorable for r in responses) / n
        pct_unfav = 100 * sum(r.get(code) == unfavorable for r in responses) / n
        scores[code] = pct_fav - pct_unfav + 100
    ics = sum(scores.values()) / 6.7558 + 2.0
    return ics, scores


if __name__ == "__main__":
    responses = []
    for i, persona in enumerate(PERSONAS, start=1):
        try:
            answer = ask_persona(persona)
        except Exception as error:  # skip a persona if the answer can't be read
            print(f"Persona {i}: could not read the answer ({error})")
            continue
        responses.append({**persona, **answer})
        print(f"Persona {i}/{len(PERSONAS)} (age {persona['age']}, {persona['occupation']}): "
              f"{answer.get('PAGO')}, {answer.get('PEXP')}, {answer.get('BUS12')}, "
              f"{answer.get('BUS5')}, {answer.get('DUR')}")

    # Save every answer so we never have to pay to run it again
    out_file = OUTPUT_DIR / f"responses_{MONTH}.json"
    out_file.write_text(json.dumps(responses, indent=2))

    if not responses:
        raise SystemExit("No answers could be read. Check the error messages above.")
    
    ics, scores = compute_ics(responses)
    print("\nComponent scores:", {k: round(v, 1) for k, v in scores.items()})
    print(f"Synthetic ICS for {MONTH}: {ics:.1f}")
    if REAL_INDEX is not None:
        print(f"Real Michigan ICS:        {REAL_INDEX:.1f}")
        print(f"Difference:               {ics - REAL_INDEX:+.1f}")
    print(f"Saved all answers to {out_file}")