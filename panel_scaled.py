"""Run the LangGraph panel (answer -> judge -> retry) on the larger generated panel, in parallel.

Run (after generate_personas.py):
    uv run python panel_scaled.py 2025-04
    uv run python panel_scaled.py 2024-12
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import panel_mini as pm
from panel_graph import app

PERSONAS_FILE = Path("personas_200.json")
WORKERS = 5          # personas interviewed at the same time (keep low to respect API rate limits)


def interview(persona: dict) -> dict | None:
    for attempt in range(3):  # retry a few times if the API is busy
        try:
            state = app.invoke({"persona": persona, "answer": None, "first_answer": None, "judge": None, "retries": 0})
            return {
                **persona,
                "first_answer": state["first_answer"],
                "final_answer": state["answer"],
                "judge_score": state["judge"]["score"],
                "judge_issues": state["judge"]["issues"],
                "retried": state["retries"] > 0,
            }
        except Exception as error:
            last_error = error
            time.sleep(5 * (attempt + 1))
    print(f"  skipped one persona ({last_error})")
    return None


if __name__ == "__main__":
    month = sys.argv[1] if len(sys.argv) > 1 else pm.MONTH
    pm.NEWS_SUMMARY = pm.NEWS_SUMMARIES[month]  # build_prompt and the judge read the news from panel_mini
    personas = json.loads(PERSONAS_FILE.read_text())
    print(f"Interviewing {len(personas)} personas for {month} ({WORKERS} at a time)...")

    results = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for i, result in enumerate(pool.map(interview, personas), start=1):
            if result:
                results.append(result)
            if i % 20 == 0:
                print(f"  {i}/{len(personas)} done")

    if not results:
        raise SystemExit("No answers were collected, so the index can't be computed.")

    ics_before, _ = pm.compute_ics([{**r, **r["first_answer"]} for r in results])
    ics_after, scores = pm.compute_ics([{**r, **r["final_answer"]} for r in results])
    print(f"\nPersonas answered:              {len(results)}/{len(personas)}")
    print(f"Personas retried after judge:   {sum(r['retried'] for r in results)}")
    print(f"Average judge score:            {sum(r['judge_score'] for r in results) / len(results):.2f}/5")
    print(f"Synthetic ICS before judge:     {ics_before:.1f}")
    print(f"Synthetic ICS after judge:      {ics_after:.1f}")
    print(f"Real Michigan ICS ({month}):    {pm.REAL_INDEXES[month]}")
    print(f"Component scores: {scores}")

    out_file = pm.OUTPUT_DIR / f"graph_{month}_n{len(personas)}.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"Saved all answers to {out_file}")