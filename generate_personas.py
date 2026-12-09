"""Generate a larger synthetic panel (e.g. 200 personas) that follows the U.S. adult population.

Step 1 - sample the "skeleton" of each persona from real published shares:
  - Age (U.S. Census, Vintage 2024): of all U.S. residents, 18% are 65+, 18% are 50-64 and
    21.5% are under 18, so among ADULTS about 54% are 18-49, 23% are 50-64 and 23% are 65+.
  - Region (U.S. Census, adults 18+, July 2024): Northeast 46.3M, Midwest 54.4M,
    South 103.3M, West 62.9M.
  - Party identification (Gallup, 2024 average): 28% Democrat, 28% Republican, 43% independent.
Step 2 - Claude fills in the rest of each profile (job, household income, education,
  news attention, recent finances, assets) so the combination is realistic for that age,
  region and party. Sampling every trait separately would create impossible people
  (e.g. a 19-year-old student earning $250,000).
Step 3 - check the result against an outside benchmark: the Federal Reserve SHED survey
  (2023) found 19% of adults with family income under $25,000 and 37% with $100,000 or more.

Run:
    uv run python generate_personas.py
"""
import json
import random
from pathlib import Path

from panel_mini import MODEL, client

N_PERSONAS = 200
BATCH = 20
SEED = 42
OUT_FILE = Path("personas_200.json")

AGE_BANDS = [((18, 49), 0.541), ((50, 64), 0.229), ((65, 85), 0.229)]
REGIONS = {"Northeast": 46.3, "Midwest": 54.4, "South": 103.3, "West": 62.9}
PARTIES = {"Democrat": 28, "Republican": 28, "Independent": 43}
INCOME_BANDS = {"under $25,000": 19, "$25,000 to $99,999": 44, "$100,000 or more": 37}

def skeleton(rng: random.Random) -> dict:
    (low, high), = rng.choices([band for band, _ in AGE_BANDS], weights=[w for _, w in AGE_BANDS])
    return {
        "age": rng.randint(low, high),
        "region": rng.choices(list(REGIONS), weights=list(REGIONS.values()))[0],
        "politics": rng.choices(list(PARTIES), weights=list(PARTIES.values()))[0],
        "income_band": rng.choices(list(INCOME_BANDS), weights=list(INCOME_BANDS.values()))[0],
    }


def fill_profiles(skeletons: list[dict]) -> list[dict]:
    prompt = f"""Below are {len(skeletons)} American adults, each with an age, region and political identity.
Complete each profile so that, as a group, they look like a realistic random sample of U.S. adults:
typical jobs (including retirees, students, homemakers and some unemployed people), realistic household
incomes for their age and job (many people earn under $50,000; some earn over $150,000), a realistic mix
of education levels, and varied personal situations. Do not make everyone middle class.

Fields to add for each person:
- "occupation": short job description
- "income": yearly household income in dollars, as an integer, INSIDE the person's income_band (0 is allowed only for "under $25,000")
- "education": one of "less than high school", "high school", "some college", "bachelor's", "master's", "professional degree", "trade school"
- "news_attention": one of "low", "medium", "high"
- "recent_finances": one short phrase about how their money has been lately
- "assets": one short phrase, e.g. "renter, no investments" or "homeowner, has a 401(k)"

Keep age, region and politics exactly as given.

People:
{json.dumps(skeletons)}

Respond ONLY with a JSON list of {len(skeletons)} objects, in the same order, with all fields."""
    message = client.messages.create(model=MODEL, max_tokens=8000, messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in message.content if b.type == "text")
    start, end = text.find("["), text.rfind("]") + 1
    people = json.loads(text[start:end])
    # keep the sampled skeleton even if the model changed it
    return [{**p, **s} for p, s in zip(people, skeletons)]


if __name__ == "__main__":
    rng = random.Random(SEED)
    skeletons = [skeleton(rng) for _ in range(N_PERSONAS)]
    personas = []
    for i in range(0, N_PERSONAS, BATCH):
        batch = fill_profiles(skeletons[i:i + BATCH])
        personas.extend(batch)
        print(f"Generated {len(personas)}/{N_PERSONAS} personas")

    OUT_FILE.write_text(json.dumps(personas, indent=2))
    print(f"\nSaved {len(personas)} personas to {OUT_FILE}")

    n = len(personas)
    share = lambda test: 100 * sum(test(p) for p in personas) / n
    print("\nCheck against real U.S. shares:")
    print(f"  Age 65+:            {share(lambda p: p['age'] >= 65):5.1f}%  (Census: ~23% of adults)")
    print(f"  South:              {share(lambda p: p['region'] == 'South'):5.1f}%  (Census: ~39% of adults)")
    print(f"  Independents:       {share(lambda p: p['politics'] == 'Independent'):5.1f}%  (Gallup 2024: 43%)")
    print(f"  Income < $25k:      {share(lambda p: p['income'] < 25000):5.1f}%  (Fed SHED 2023: 19%)")
    print(f"  Income >= $100k:    {share(lambda p: p['income'] >= 100000):5.1f}%  (Fed SHED 2023: 37%)")