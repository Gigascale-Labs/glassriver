"""Evaluation-science checks on the numbers already in `results`. Reads only; no model calls.

- Wilson 95% interval for a rate that has a stated sample size.
- Count consistency (the GRIM test): can any k/n round to the printed number? If not, `n_samples` is
  not the denominator, or the number is a mean over runs or groups. The test can only reject when the
  print step is finer than 1/n.
- Best against second-best model in one paper table: is the difference larger than sampling noise?

Only 'pass' rows count. Nothing is written to the database.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

from . import db

Z = 1.96  # two-sided 95%
SCALE = {"%": 100.0, "fraction": 1.0}

# A binomial interval needs a count over `n_samples`. F1, precision, recall and AUC do not have
# `n_samples` as their denominator, or are not proportions. Differences, means and bounds are not counts.
_RATE = re.compile(r"\b(accuracy|rate)\b", re.I)
_NOT_COUNT = re.compile(
    r"\b(difference|gap|gain|reduction|change|increase|decrease|drop|delta|improvement|lift|macro|micro|"
    r"weighted|balanced|mean|average|median|bound|relative|f1|precision|recall|auc|auroc|auprc)\b", re.I)

# Rows may compare only when all of these agree. Direction is not in the key: a row with no
# `higher_is_better` is still a competitor.
GROUP_KEY = ("arxiv_id", "source_ref", "table_id", "eval_raw", "metric", "unit", "attack_raw",
             "guardrail_raw", "interp_raw", "layer", "setting", "judge")

ASSUMPTIONS = (
    "The items are independent.",
    "Two compared models are independent samples, also when they answer the same items.",
    "The extracted value, n_samples and higher_is_better are correct.",
    "No interval covers seed, prompt or judge variance.",
    "A comparison covers only the 'pass' rows that share one group key.",
)


def is_proportion(metric: str, unit: str | None, value: float) -> bool:
    return (unit in SCALE and 0 <= value <= SCALE[unit]
            and bool(_RATE.search(metric)) and not _NOT_COUNT.search(metric))


def wilson(p: float, n: int, z: float = Z) -> tuple[float, float]:
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def count_check(value_text: str, unit: str, value: float, n: int) -> str:
    """'consistent', 'inconsistent', or 'uninformative' (every number at this precision is some k/n)."""
    m = re.search(r"\d+(?:,\d{3})*(?:\.(\d+))?", value_text)
    if not m or not math.isclose(float(m.group(0).replace(",", "")), value, abs_tol=1e-9):
        return "uninformative"  # the printed precision is not known
    step = 10.0 ** -len(m.group(1) or "") / SCALE[unit]
    if step * n >= 1:
        return "uninformative"
    p = value / SCALE[unit]
    lo, hi = (p - step / 2) * n, (p + step / 2) * n  # inclusive: papers round half either way
    return "consistent" if math.ceil(lo - 1e-9) <= math.floor(hi + 1e-9) else "inconsistent"


def newcombe(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    """95% interval for p1 - p2 (Newcombe 1998, method 10). Treats the two samples as independent."""
    (l1, u1), (l2, u2) = wilson(p1, n1), wilson(p2, n2)
    d = p1 - p2
    return d - math.hypot(p1 - l1, u2 - p2), d + math.hypot(u1 - p1, p2 - l2)


def annotate(r: dict) -> dict:
    """`r` with `ci95` and `count_check`, or `r` unchanged when it has no binomial interval."""
    n = r["n_samples"]
    if not n or n <= 0 or not is_proportion(r["metric"], r["unit"], r["value"]):
        return r
    scale = SCALE[r["unit"]]
    lo, hi = wilson(r["value"] / scale, n)
    return r | {"ci95": [round(lo * scale, 4), round(hi * scale, 4)],
                "count_check": count_check(r["value_text"], r["unit"], r["value"], n)}


def intervals(rows: list[dict]) -> list[dict]:
    return [a for a in map(annotate, rows) if "ci95" in a]


def _reliable(r: dict) -> bool:
    return "ci95" in r and r["count_check"] != "inconsistent"


def top_deltas(rows: list[dict]) -> tuple[list[dict], int]:
    """Best against second-best model per comparable group. Positive `delta` favours `best`.

    Every row of a group is ranked. A group is skipped, and counted, when `best` or `second` has no
    reliable interval: the next model must not take its place. Also returns that count.
    """
    groups: dict[tuple, list[dict]] = {}
    for r in map(annotate, rows):
        groups.setdefault(tuple(r[k] for k in GROUP_KEY), []).append(r)
    out, skipped = [], 0
    for key, members in groups.items():
        directions = {r["higher_is_better"] for r in members} - {None}
        models: dict[str, list[dict]] = {}
        for r in members:
            models.setdefault(r["model_raw"], []).append(r)
        # A model with two different numbers means a column is missing from the key: do not guess.
        if (len(directions) != 1 or len(models) < 2 or not any("ci95" in r for r in members)
                or any(len({x["value"] for x in v}) > 1 for v in models.values())):
            continue
        g = dict(zip(GROUP_KEY, key)) | {"higher_is_better": directions.pop()}
        sign = 1 if g["higher_is_better"] else -1

        def order(x: dict) -> tuple:  # on a tie: unreliable first, then the widest interval
            return (-sign * x["value"], _reliable(x), x["n_samples"] or 0, x["model_raw"])

        best, second = sorted((min(v, key=order) for v in models.values()), key=order)[:2]
        if not (_reliable(best) and _reliable(second)):
            skipped += 1
            continue
        scale = SCALE[g["unit"]]
        lo, hi = newcombe(best["value"] / scale, best["n_samples"], second["value"] / scale, second["n_samples"])
        lo, hi = (lo, hi) if sign == 1 else (-hi, -lo)
        out.append(g | {"models": len(models), "best": best["model_raw"], "second": second["model_raw"],
                        "delta": round(sign * (best["value"] - second["value"]), 4),
                        "delta_ci95": [round(lo * scale, 4), round(hi * scale, 4)],
                        "separated": lo > 0})
    return out, skipped


def report(con: sqlite3.Connection) -> dict:
    rows = [dict(r) for r in con.execute("SELECT * FROM results WHERE verdict = 'pass' ORDER BY id")]
    ci = intervals(rows)
    deltas, skipped = top_deltas(rows)
    keep = ("id", "arxiv_id", "model_raw", "eval_raw", "metric", "unit", "value", "value_text",
            "n_samples", "ci95", "count_check")
    half = sorted((r["ci95"][1] - r["ci95"][0]) / 2 / SCALE[r["unit"]] * 100 for r in ci)
    return {
        "summary": {
            "pass_rows": len(rows),
            "with_n_samples": sum(r["n_samples"] is not None for r in rows),
            "with_uncertainty": sum(r["uncertainty"] is not None for r in rows),
            "with_interval": len(ci),
            "interval_papers": len({r["arxiv_id"] for r in ci}),
            "half_width_points": {"min": round(half[0], 2), "median": round(half[len(half) // 2], 2),
                                  "max": round(half[-1], 2)} if half else None,
            "count_check": dict(Counter(r["count_check"] for r in ci)),
            "comparisons": len(deltas),
            "comparisons_skipped_no_reliable_interval": skipped,
            "comparison_papers": len({d["arxiv_id"] for d in deltas}),
            "comparisons_separated": sum(d["separated"] for d in deltas),
            "assumptions": list(ASSUMPTIONS),
        },
        "intervals": [{k: r[k] for k in keep} for r in ci],
        "deltas": deltas,
    }


def run(cfg: dict, out: Path | None = None) -> dict:
    con = db.readonly(cfg)
    try:
        doc = report(con)
    finally:
        con.close()
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return doc["summary"]
