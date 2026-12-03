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
MONTH = "2024-12"           # the month to run: "2025-04" or "2024-12"

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Real Michigan ICS and a news summary for each month.
#    Do NOT mention the month or the year, so the model cannot "remember" results.
# ---------------------------------------------------------------------------
REAL_INDEXES = {
    "2025-04": 52.2,
    "2024-12": 74.0,
}

NEWS_SUMMARIES = {
    "2025-04": """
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
""",
    "2024-12": """
- Inflation has cooled a lot from its peak and is now running a little under 3% a year,
  although prices for groceries, rent and insurance remain much higher than a few years ago.
- The unemployment rate is low, around 4%, and employers are still adding jobs.
- The Federal Reserve cut interest rates again, but signaled it may cut more slowly next year.
- The stock market is near record highs after a strong year.
- Gas prices are lower than last year, around $3 a gallon in much of the country.
- Mortgage rates are still high, close to 7%, so buying a home remains expensive.
- A new administration is about to take office and has promised tax cuts and less
  regulation, but also proposed new tariffs on imports from Canada, Mexico and China.
""",
}

REAL_INDEX = REAL_INDEXES[MONTH]
NEWS_SUMMARY = NEWS_SUMMARIES[MONTH]

# ---------------------------------------------------------------------------
# 2. Personas (20 hand-made, varied profiles; Census data comes later)
# ---------------------------------------------------------------------------
PERSONAS = [
    {"age": 22, "income": 28000, "region": "West", "occupation": "barista", "education": "some college",
     "politics": "Democrat", "news_attention": "low", "recent_finances": "tight but managing, got a small raise this year", "assets": "renter, no investments"},
    {"age": 27, "income": 65000, "region": "Northeast", "occupation": "software developer", "education": "bachelor's",
     "politics": "Independent", "news_attention": "high", "recent_finances": "stable, saving a little each month", "assets": "renter, has a 401(k)"},
    {"age": 31, "income": 42000, "region": "South", "occupation": "retail store manager", "education": "high school",
     "politics": "Republican", "news_attention": "medium", "recent_finances": "stable, nothing has really changed", "assets": "renter, no investments"},
    {"age": 35, "income": 95000, "region": "Midwest", "occupation": "nurse", "education": "bachelor's",
     "politics": "Independent", "news_attention": "low", "recent_finances": "doing well, lots of overtime this year", "assets": "homeowner, has a 401(k)"},
    {"age": 38, "income": 31000, "region": "South", "occupation": "warehouse worker", "education": "high school",
     "politics": "Republican", "news_attention": "low", "recent_finances": "struggling with rent and groceries", "assets": "renter, no investments"},
    {"age": 41, "income": 140000, "region": "West", "occupation": "marketing director", "education": "master's",
     "politics": "Democrat", "news_attention": "high", "recent_finances": "comfortable, but worried about layoffs at work", "assets": "homeowner, stocks and 401(k)"},
    {"age": 44, "income": 52000, "region": "Midwest", "occupation": "truck driver", "education": "high school",
     "politics": "Republican", "news_attention": "medium", "recent_finances": "stable, fuel costs matter a lot to you", "assets": "homeowner, no investments"},
    {"age": 47, "income": 78000, "region": "Northeast", "occupation": "public school teacher", "education": "master's",
     "politics": "Democrat", "news_attention": "high", "recent_finances": "stable, small yearly raise", "assets": "homeowner, has a pension"},
    {"age": 50, "income": 36000, "region": "South", "occupation": "home health aide", "education": "high school",
     "politics": "Democrat", "news_attention": "low", "recent_finances": "tight, prices keep going up", "assets": "renter, no investments"},
    {"age": 53, "income": 210000, "region": "Northeast", "occupation": "lawyer", "education": "professional degree",
     "politics": "Republican", "news_attention": "high", "recent_finances": "doing well, business is busy", "assets": "homeowner, large stock portfolio"},
    {"age": 56, "income": 60000, "region": "West", "occupation": "electrician", "education": "trade school",
     "politics": "Independent", "news_attention": "low", "recent_finances": "steady work, nothing has changed", "assets": "homeowner, small 401(k)"},
    {"age": 59, "income": 47000, "region": "Midwest", "occupation": "factory supervisor", "education": "high school",
     "politics": "Republican", "news_attention": "medium", "recent_finances": "stable, but the plant cut some shifts", "assets": "homeowner, has a 401(k)"},
    {"age": 62, "income": 88000, "region": "South", "occupation": "accountant", "education": "bachelor's",
     "politics": "Republican", "news_attention": "high", "recent_finances": "comfortable, planning to retire soon", "assets": "homeowner, stocks and 401(k)"},
    {"age": 65, "income": 30000, "region": "Midwest", "occupation": "retired (Social Security)", "education": "high school",
     "politics": "Democrat", "news_attention": "medium", "recent_finances": "fixed income, careful with spending", "assets": "homeowner, no investments"},
    {"age": 68, "income": 72000, "region": "West", "occupation": "retired engineer", "education": "bachelor's",
     "politics": "Independent", "news_attention": "high", "recent_finances": "comfortable pension, stable", "assets": "homeowner, retirement savings in stocks"},
    {"age": 71, "income": 25000, "region": "South", "occupation": "retired cashier", "education": "high school",
     "politics": "Republican", "news_attention": "low", "recent_finances": "tight, depends on Social Security", "assets": "renter, no investments"},
    {"age": 74, "income": 110000, "region": "Northeast", "occupation": "retired physician", "education": "professional degree",
     "politics": "Democrat", "news_attention": "high", "recent_finances": "very comfortable", "assets": "homeowner, large stock portfolio"},
    {"age": 25, "income": 19000, "region": "Northeast", "occupation": "part-time student worker", "education": "some college",
     "politics": "Democrat", "news_attention": "medium", "recent_finances": "tight, student loans", "assets": "renter, no investments"},
    {"age": 33, "income": 58000, "region": "West", "occupation": "small business owner (restaurant)", "education": "some college",
     "politics": "Independent", "news_attention": "medium", "recent_finances": "sales are okay, costs went up", "assets": "renter, some savings"},
    {"age": 46, "income": 0, "region": "South", "occupation": "unemployed, looking for work", "education": "high school",
     "politics": "Republican", "news_attention": "low", "recent_finances": "lost job a few months ago, living on savings", "assets": "renter, no investments"},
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
    return f"""You are a survey respondent in the United States. Answer as this specific person would,
the way real people answer phone surveys: quickly, based mostly on your own life.
 
Your profile:
- Age: {persona['age']}
- Household income: {income}
- Region: {persona['region']}
- Occupation: {persona['occupation']}
- Education: {persona['education']}
- Political identity: {persona['politics']}
- How closely you follow economic news: {persona['news_attention']}
- Your recent personal finances: {persona['recent_finances']}
- Home and investments: {persona['assets']}
 
How real people answer this survey:
- Most people judge the economy mainly through their own finances, prices they pay, and their job.
- People who follow the news only a little are not strongly moved by headlines.
- Your political identity can shape how you see the national economy, as it does for real people.
- Many people answer "same" or "uncertain" when nothing big has changed in their own life.
 
Recent economic news (you may have heard some of it, depending on how closely you follow the news):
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