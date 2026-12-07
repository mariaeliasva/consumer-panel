"""Synthetic Consumer Panel with an LLM-as-judge, built with LangGraph.

For each persona the graph runs:

    answer  ->  judge  ->  (realistic?)  ->  done
                  |
                  +-- not realistic -> answer again with the judge's feedback (max 1 retry)

The judge works like a reward model in RLHF: it scores how realistic each answer is
for that person. It never sees the real Michigan index, so it cannot leak the result.

Run (uses MONTH, PERSONAS, news and prompt from panel_mini.py):
    uv run python panel_graph.py
The API (api.py) calls run_panel() for any month.
"""
import json
from typing import TypedDict

from langgraph.graph import END, StateGraph

import panel_mini as pm
from panel_mini import MODEL, OUTPUT_DIR, PERSONAS, QUESTIONS, build_prompt, client, compute_ics

MAX_RETRIES = 1     # how many times a persona can answer again after the judge
PASS_SCORE = 3      # judge scores 1-5; 3 or more counts as realistic


def call_claude(prompt: str) -> dict:
    """Send a prompt to Claude and return the JSON object in its answer."""
    message = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(block.text for block in message.content if block.type == "text").strip()
    start, end = text.find("{"), text.rfind("}") + 1
    return json.loads(text[start:end])


def judge_prompt(persona: dict, answer: dict) -> str:
    answers_text = "\n".join(
        f"- {code} ({text}): {answer.get(code)}" for code, (text, _) in QUESTIONS.items()
    )
    profile = "\n".join(f"- {key}: {value}" for key, value in persona.items())
    return f"""You are an expert in survey research reviewing answers from a simulated respondent
to the University of Michigan Survey of Consumers.

Respondent profile:
{profile}

News the respondent may have heard:
{pm.NEWS_SUMMARY}

The respondent's answers:
{answers_text}

The respondent's reasoning: "{answer.get('reasoning', '')}"

How realistic are these answers for a real American with exactly this profile?
Consider whether the person:
- overreacts to headlines instead of judging mainly by their own finances
- gives answers that contradict their own profile (income, job, recent finances, assets)
- ignores how their political identity usually shapes views of the national economy
- picks "same" or "uncertain" by default without a reason from their own life

Respond ONLY with a JSON object, with no other text, in this format:
{{"score": 1-5, "issues": "one sentence on what is unrealistic, or 'none'"}}"""


class PersonaState(TypedDict):
    persona: dict
    answer: dict | None
    first_answer: dict | None
    judge: dict | None
    retries: int


def answer_node(state: PersonaState) -> dict:
    prompt = build_prompt(state["persona"])
    is_retry = state["judge"] is not None
    if is_retry:
        prompt += (
            "\n\nA survey reviewer said your previous answers may not be realistic for this person: "
            f"{state['judge']['issues']}\nThink again and answer the way this person really would."
        )
    answer = call_claude(prompt)
    return {
        "answer": answer,
        "first_answer": state["first_answer"] or answer,
        "retries": state["retries"] + (1 if is_retry else 0),
    }


def judge_node(state: PersonaState) -> dict:
    judge = call_claude(judge_prompt(state["persona"], state["answer"]))
    judge["score"] = int(judge.get("score", 0))
    return {"judge": judge}


def route(state: PersonaState) -> str:
    if state["judge"]["score"] < PASS_SCORE and state["retries"] < MAX_RETRIES:
        return "retry"
    return "done"


graph = StateGraph(PersonaState)
graph.add_node("answer", answer_node)
graph.add_node("judge", judge_node)
graph.set_entry_point("answer")
graph.add_edge("answer", "judge")
graph.add_conditional_edges("judge", route, {"retry": "answer", "done": END})
app = graph.compile()


def run_panel(month: str, use_judge: bool = True, verbose: bool = True) -> dict:
    """Run the whole panel for one month and return a summary (also saved to outputs/)."""
    pm.NEWS_SUMMARY = pm.NEWS_SUMMARIES[month]  # build_prompt and the judge read the news from panel_mini
    results = []
    for i, persona in enumerate(PERSONAS, start=1):
        try:
            if use_judge:
                state = app.invoke({"persona": persona, "answer": None, "first_answer": None, "judge": None, "retries": 0})
            else:
                answer = call_claude(build_prompt(persona))
                state = {"answer": answer, "first_answer": answer, "judge": {"score": None, "issues": "judge off"}, "retries": 0}
        except Exception as error:  # skip a persona if an answer can't be read
            print(f"Persona {i}: could not read the answer ({error})")
            continue
        results.append({
            **persona,
            "first_answer": state["first_answer"],
            "final_answer": state["answer"],
            "judge_score": state["judge"]["score"],
            "judge_issues": state["judge"]["issues"],
            "retried": state["retries"] > 0,
        })
        if verbose:
            mark = "retried" if state["retries"] else "ok"
            print(f"Persona {i}/{len(PERSONAS)} ({persona['occupation']}): judge {state['judge']['score']}/5, {mark}")

    if not results:
        raise RuntimeError("No answers were collected, so the index can't be computed.")

    ics_before, _ = compute_ics([{**r, **r["first_answer"]} for r in results])
    ics_after, scores = compute_ics([{**r, **r["final_answer"]} for r in results])
    judged = [r["judge_score"] for r in results if r["judge_score"] is not None]
    suffix = "" if use_judge else "_nojudge"
    out_file = OUTPUT_DIR / f"graph_{month}{suffix}.json"
    out_file.write_text(json.dumps(results, indent=2))
    return {
        "month": month,
        "personas": len(results),
        "used_judge": use_judge,
        "retried": sum(r["retried"] for r in results),
        "avg_judge_score": round(sum(judged) / len(judged), 2) if judged else None,
        "synthetic_ics_before_judge": round(ics_before, 1),
        "synthetic_ics": round(ics_after, 1),
        "real_ics": pm.REAL_INDEXES[month],
        "component_scores": scores,
        "saved_to": str(out_file),
    }


if __name__ == "__main__":
    summary = run_panel(pm.MONTH)
    print(f"\nPersonas retried after the judge: {summary['retried']}/{summary['personas']}")
    print(f"Average judge score (final):      {summary['avg_judge_score']}/5")
    print(f"Synthetic ICS before judge:       {summary['synthetic_ics_before_judge']}")
    print(f"Synthetic ICS after judge:        {summary['synthetic_ics']}")
    print(f"Real Michigan ICS ({summary['month']}):      {summary['real_ics']}")
    print(f"Component scores after judge: {summary['component_scores']}")
    print(f"Saved all answers to {summary['saved_to']}")