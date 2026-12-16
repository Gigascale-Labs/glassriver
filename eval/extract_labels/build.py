"""Build label files from a scratch labelling module (kept for provenance).
Usage: build.py LABELS.py GOLD.py [GOLD2.py ...] --split dev|heldout --run RUN.jsonl --work WORK.sqlite
Appends to precision_labels.jsonl, recall_gold.jsonl, excerpts.jsonl, sample.json."""
import argparse, importlib.util, json, sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ["model", "eval", "attack", "guardrail", "metric", "value", "value_text", "unit", "higher_is_better", "setting", "judge", "self_reported"]


def load(p):
    s = importlib.util.spec_from_file_location("m", p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


ap = argparse.ArgumentParser()
ap.add_argument("labels"); ap.add_argument("gold", nargs="*")
ap.add_argument("--split", required=True); ap.add_argument("--run", required=True); ap.add_argument("--work", required=True)
ap.add_argument("--labeller", default="claude-sonnet-5-5 (agent, gr20)")
ap.add_argument("--run-name", default="extract-v3 baseline, Qwen3-30B-A3B")
a = ap.parse_args()
L = load(a.labels).L
G = {}
for g in a.gold:
    G.update(load(g).G)
runs = {r["chunk_id"]: r for r in map(json.loads, open(a.run))}
w = sqlite3.connect(a.work); w.row_factory = sqlite3.Row
C = {c["id"]: dict(c) for c in w.execute("select * from chunks")}
P = {p["arxiv_id"]: dict(p) for p in w.execute("select arxiv_id,title,abstract from corpus")}
with open(HERE / "precision_labels.jsonl", "a") as f:
    for cid, rows in L.items():
        r = runs[cid]
        for i, x in enumerate(r["rows"]):
            if i not in rows:
                continue
            lab, codes, note = rows[i]
            f.write(json.dumps({"arxiv_id": r["arxiv_id"], "chunk_ref": r["ref"], "split": a.split, "run": a.run_name,
                                "row": {k: x.get(k) for k in FIELDS}, "label": lab, "codes": codes, "note": note,
                                "rubric": "extract-rubric-v1", "labeller": a.labeller}) + "\n")
with open(HERE / "recall_gold.jsonl", "a") as f:
  if G:
    for cid, (complete, items) in G.items():
        r = runs[cid]
        f.write(json.dumps({"arxiv_id": r["arxiv_id"], "chunk_ref": r["ref"], "split": a.split, "complete": complete,
                            "gold": [{"model": m, "condition": c, "value_text": v, "optional": bool(o)} for m, c, v, o in items],
                            "rubric": "extract-rubric-v1", "labeller": a.labeller}) + "\n")
with open(HERE / "excerpts.jsonl", "a") as f:
    for cid in sorted(G):
        c = C[cid]; p = P[c["arxiv_id"]]
        f.write(json.dumps({"arxiv_id": c["arxiv_id"], "chunk_ref": c["ref"], "split": a.split, "kind": c["kind"], "title": p["title"],
                            "abstract": p["abstract"], "text": c["text"]}) + "\n")
print("labelled rows", sum(len(v) for v in L.values()), "chunks", len(set(L) | set(G)))
