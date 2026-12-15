"""Score the gate against eval/gate_gold.jsonl. Re-gates the labelled papers
only (n = 90: 40 tuning, 50 first held-out; both now used as dev)."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
gold = [json.loads(line) for line in (ROOT / "eval" / "gate_gold.jsonl").open()]
ids = [g["arxiv_id"] for g in gold]
con = sqlite3.connect(ROOT / "data" / "work" / "work.sqlite")
q = ",".join("?" * len(ids))
con.execute(f"UPDATE corpus SET gate = NULL, gate_reason = NULL WHERE arxiv_id IN ({q})", ids)
# Hide every other ungated paper for the length of the run.
con.execute(f"UPDATE corpus SET prefilter = -1 - prefilter WHERE gate IS NULL AND prefilter >= 0 AND arxiv_id NOT IN ({q})", ids)
con.execute(f"UPDATE corpus SET prefilter = 1.0 WHERE arxiv_id IN ({q})", ids)
con.commit()
try:
    subprocess.run([sys.executable, "-m", "glassriver.cli", "gate"], cwd=ROOT, check=True, capture_output=True)
finally:
    con.execute("UPDATE corpus SET prefilter = -1 - prefilter WHERE prefilter < 0")
    con.commit()
got = dict(con.execute(f"SELECT arxiv_id, gate FROM corpus WHERE arxiv_id IN ({q})", ids))
reasons = dict(con.execute(f"SELECT arxiv_id, gate_reason FROM corpus WHERE arxiv_id IN ({q})", ids))
tp = sum(g["label"] == "yes" and got[g["arxiv_id"]] == "yes" for g in gold)
fp = sum(g["label"] == "no" and got[g["arxiv_id"]] == "yes" for g in gold)
fn = sum(g["label"] == "yes" and got[g["arxiv_id"]] == "no" for g in gold)
print(f"n={len(gold)} yes_labels={tp + fn} tp={tp} fp={fp} fn={fn} "
      f"recall={tp / max(1, tp + fn):.2f} precision={tp / max(1, tp + fp):.2f}")
for g in gold:
    if g["label"] != got[g["arxiv_id"]]:
        print(f"  {g['label']}->{got[g['arxiv_id']]} {g['title'][:60]} | {reasons[g['arxiv_id']][:80]} | {g.get('note', '')}")
