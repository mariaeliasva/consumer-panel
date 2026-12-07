"""FastAPI app for the Synthetic Consumer Panel.

Run locally:
    uv run fastapi dev api.py
Then open http://127.0.0.1:8000/docs
"""
import json

from fastapi import FastAPI, HTTPException, Query

import panel_mini as pm
from panel_graph import run_panel

app = FastAPI(
    title="Synthetic Consumer Panel",
    description="LLM personas answer the University of Michigan consumer sentiment survey. "
                "An LLM-as-judge (built with LangGraph) reviews each answer.",
)


@app.get("/")
def home():
    return {"message": "Synthetic Consumer Panel API. Go to /docs to try it."}


@app.get("/months")
def months():
    """Months the panel can simulate, with the real Michigan index for each."""
    return [{"month": m, "real_ics": ics} for m, ics in pm.REAL_INDEXES.items()]


@app.get("/results/{month}")
def results(month: str):
    """Saved results of the last judge run for a month (free and instant: no new API calls)."""
    path = pm.OUTPUT_DIR / f"graph_{month}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No saved run for {month}. Try /simulate first.")
    saved = json.loads(path.read_text())
    ics, scores = pm.compute_ics([{**r, **r["final_answer"]} for r in saved])
    return {
        "month": month,
        "synthetic_ics": round(ics, 1),
        "real_ics": pm.REAL_INDEXES.get(month),
        "component_scores": scores,
        "personas": [
            {
                "occupation": r["occupation"],
                "age": r["age"],
                "politics": r.get("politics"),
                "answers": {code: r["final_answer"].get(code) for code in pm.QUESTIONS},
                "reasoning": r["final_answer"].get("reasoning"),
                "judge_score": r["judge_score"],
            }
            for r in saved
        ],
    }


@app.get("/simulate")
def simulate(
    month: str = Query("2024-12", description="Month to simulate: 2025-04 or 2024-12"),
    use_judge: bool = Query(True, description="Review each answer with the LLM-as-judge"),
):
    """Run the whole panel live. Takes 1-4 minutes and uses API credits."""
    if month not in pm.NEWS_SUMMARIES:
        raise HTTPException(status_code=404, detail=f"Unknown month. Choose one of {list(pm.NEWS_SUMMARIES)}")
    return run_panel(month, use_judge=use_judge, verbose=False)