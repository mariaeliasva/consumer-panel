"""Measure how similar the personas sound (mode collapse) with sentence embeddings.

Each persona's reasoning is turned into an embedding (a vector of numbers that captures
its meaning). If every persona says nearly the same thing, the embeddings point the same
way and their average cosine similarity is close to 1. More diverse answers give lower values.

Run (installs the embedding library only for this script, not for the API):
    uv run --with sentence-transformers python diversity.py
"""
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

OUTPUT_DIR = Path("outputs")
RUNS = {
    "April 2025 - prompt v1": ("responses_2025-04_v1.json", None),
    "April 2025 - prompt v2": ("responses_2025-04_v2.json", None),
    "April 2025 - v2 + judge": ("graph_2025-04.json", "final_answer"),
    "December 2024 - v2 + judge": ("graph_2024-12.json", "final_answer"),
}
CODES = ["PAGO", "PEXP", "BUS12", "BUS5", "DUR"]

model = SentenceTransformer("all-MiniLM-L6-v2",device="cpu")

print(f"{'Run':<30} {'Similarity':>10} {'Distinct answer sets':>22}")
for name, (file, key) in RUNS.items():
    path = OUTPUT_DIR / file
    if not path.exists():
        print(f"{name:<30} (missing {file})")
        continue
    rows = [r[key] if key else r for r in json.loads(path.read_text())]
    texts = [r["reasoning"] for r in rows]
    emb = model.encode(texts, normalize_embeddings=True)
    sim = emb @ emb.T                      # cosine similarity between every pair of personas
    n = len(texts)
    avg_sim = (sim.sum() - n) / (n * (n - 1))   # average, leaving out each persona vs itself
    distinct = len({tuple(r[c] for c in CODES) for r in rows})
    print(f"{name:<30} {avg_sim:>10.3f} {distinct:>15} of {n}")

print("\nSimilarity: 1.0 = every persona says the same thing; lower = more diverse voices.")