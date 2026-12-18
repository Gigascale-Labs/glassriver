"""GR 178: re-score the GB 52 method runs offline with the deterministic metric layer (glassriver/metrics.py).

  python3 eval/gb52_method/metric_layer.py                       the six runs control-r1..3, rolecheck-r1..3
  python3 eval/gb52_method/metric_layer.py runs/control-r1 ...   chosen runs
  --json out.json    write the table; --detail list every row the layer drops or changes

No model call, no database. The layer runs on the rows the run passed (`final_pass`), one chunk at a time, as in
the pipeline. A row it fails is dropped. A row it splits keeps the parent's verdict (assumption: the judge would
pass each part). The labels of eval/gb52_method/labels.jsonl and eval/gb52_gate/precision_labels.jsonl belong to
a row's old fields. A row whose metric, value_text or higher_is_better the layer changes has no label: it is
counted as `changed`, and precision is given with `changed` rows counted wrong (floor), counted right (ceiling)
and by carry (old OK stays OK; an old row whose only code was E4 counts as fixed; other errors stay errors).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import score  # noqa: E402
from glassriver import metrics  # noqa: E402

DEFAULT_RUNS = [f"{k}-r{i}" for k in ("control", "rolecheck") for i in (1, 2, 3)]
NEW_ID = 10**6


def hib(v):
    return None if v is None else int(bool(v))


def sig(r: dict) -> tuple:
    return (score.norm(r.get("metric")), score.number(r.get("value_text")), hib(r.get("higher_is_better")))


def gate_codes() -> dict[str, list[str]]:
    out = {}
    for line in score.GATE_LABELS.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[d["id"]] = d.get("codes") or ([d["label"]] if d["label"] != "OK" else [])
    return out


def run_layer(rows: list[dict], chunks: dict) -> tuple[list[dict], dict[int, dict], list[tuple[dict, str]]]:
    """(rows after the layer, parent row by new row id, failed rows). Only `final_pass` rows go in."""
    by_chunk: dict[tuple, list[dict]] = {}
    for r in rows:
        if r.get("final_pass"):
            by_chunk.setdefault((r["arxiv_id"], r["source_ref"]), []).append(r)
    parent = {r["id"]: r for r in rows}
    out: list[dict] = [{**r} for r in rows if not r.get("final_pass")]
    failed: list[tuple[dict, str]] = []
    nxt = NEW_ID
    for k, rs in by_chunk.items():
        chunk = chunks.get(k)
        if chunk is None:
            out += [{**r} for r in rs]
            continue
        kept, bad = metrics.apply([{**r} for r in rs], chunk)
        kept = [{**q, "higher_is_better": hib(q.get("higher_is_better"))} for q in kept]  # the database holds 0/1
        failed += bad
        seen: set[int] = set()
        for q in kept:
            if q["id"] in seen:
                parent[nxt] = parent[q["id"]]
                q = {**q, "id": nxt}
                nxt += 1
            seen.add(q["id"])
            out.append(q)
        for q, why in bad:
            out.append({**q, "final_pass": False, "layer_fail": why})
    return out, parent, failed


def score_one(sample, rows, pool, gcodes, chunks, todo=None, cells=None):
    """`todo` collects (chunk, row) of changed rows with no label; `cells` collects per-cell outcomes."""
    before = score.match(sample, rows)
    new_rows, parent, failed = run_layer(rows, chunks)
    after = score.match(sample, new_rows)
    res = Counter()
    detail = []

    def info(i, r):
        s = sample[i]
        lab = score.label_of(s, r, pool)
        if score.fieldkey(r) == score.fieldkey(s["row"]):
            codes = gcodes.get(s["id"], [])
        else:
            d = pool.get(score.poolkey(s["chunk"]["arxiv_id"], s["chunk"]["ref"], r))
            codes = (d or {}).get("codes") or ([lab] if lab and lab != "OK" else [])
        return lab, codes

    for i, (b, a) in enumerate(zip(before, after)):
        if b["status"] != "kept":
            res["not_kept_before"] += 1
            continue
        old_lab, old_codes = info(i, b["row"])
        res["kept_before"] += 1
        res["OK_before"] += old_lab == "OK"
        res["E4_before"] += old_lab == "E4"
        res["E4_in_codes_before"] += "E4" in old_codes
        res["labelled_before"] += old_lab is not None
        if a["status"] != "kept":
            kind = "OK" if old_lab == "OK" else "E4" if old_lab == "E4" else "err"
            res[f"dropped_{kind}"] += 1
            res["E4_dropped"] += old_lab == "E4"
            why = next((w for q, w in failed if q["id"] == b["row"]["id"]), "other row matched the cell")
            detail.append({"cell": sample[i]["id"], "old": old_lab, "codes": old_codes, "event": "dropped", "why": why,
                           "metric": b["row"]["metric"], "value_text": b["row"]["value_text"]})
            continue
        r = a["row"]
        res["kept_after"] += 1
        p = parent.get(r["id"], r)
        lab = score.label_of(sample[i], r, pool)
        if sig(r) == sig(p) or lab is not None:
            # unchanged, or a changed row that already has a label (same fields as a labelled row)
            res["labelled_after"] += 1
            res["OK_after"] += lab == "OK"
            res["E4_after"] += lab == "E4"
            res["E4_in_codes_after"] += "E4" in (info(i, r)[1])
            if lab is not None and sig(r) != sig(p):
                res["changed_with_label"] += 1
            continue
        res["changed"] += 1
        if todo is not None:
            todo.append((sample[i]["chunk"], r))
        ev = {"cell": sample[i]["id"], "old": old_lab, "codes": old_codes, "event": "changed",
              "metric": [p["metric"], r["metric"]], "value_text": [p["value_text"], r["value_text"]],
              "higher_is_better": [hib(p.get("higher_is_better")), hib(r.get("higher_is_better"))]}
        detail.append(ev)
        if old_lab == "OK":
            res["changed_OK"] += 1
        elif old_lab == "E4" or old_codes == ["E4"]:
            res["changed_E4"] += 1
            res["changed_E4_same_metric"] += score.norm(p["metric"]) == score.norm(r["metric"])
        else:
            res["changed_err"] += 1
        res["hib_flip"] += (hib(p.get("higher_is_better")) is not None and hib(r.get("higher_is_better")) is not None
                            and hib(p.get("higher_is_better")) != hib(r.get("higher_is_better")))
        res["hib_to_null"] += hib(p.get("higher_is_better")) is not None and hib(r.get("higher_is_better")) is None
        res["split"] += r["metric"] != p["metric"]
    if cells is not None:
        for i, (b, a) in enumerate(zip(before, after)):
            kb, ka = b["status"] == "kept", a["status"] == "kept"
            lb = score.label_of(sample[i], b["row"], pool) if kb else None
            la = score.label_of(sample[i], a["row"], pool) if ka else None
            cells.append({"kept_before": kb, "ok_before": lb == "OK", "kept_after": ka, "ok_after": la == "OK",
                          "unlabelled_after": ka and la is None})
    # rows with a new part that matches no labelled cell
    res["rows_before"] = sum(1 for r in rows if r.get("final_pass"))
    res["rows_after"] = sum(1 for r in new_rows if r.get("final_pass"))
    res["failed_rows"] = len(failed)
    return res, detail


def table(res: Counter) -> dict:
    kb, ka = res["kept_before"], res["kept_after"]
    okb = res["OK_before"]
    lo, hi = score.wilson(okb, kb)
    ok_u = res["OK_after"]
    changed = res["changed"]
    # carry: an old OK row stays OK; an old E4 row whose metric the layer renamed counts as fixed; an old E4 row
    # whose metric text is unchanged stays wrong (the layer cannot make a wrong metric name right); other errors stay.
    carry = ok_u + res["changed_OK"] + res["changed_E4"] - res["changed_E4_same_metric"]
    out = {
        "cells_kept_before": kb, "OK_before": okb,
        "precision_before": f"{okb}/{kb} = {okb / kb:.3f} ({lo:.3f}-{hi:.3f})" if kb else "-",
        "E4_before": res["E4_before"], "E4_in_codes_before": res["E4_in_codes_before"],
        "cells_kept_after": ka, "dropped_by_layer": {"OK": res["dropped_OK"], "E4": res["dropped_E4"],
                                                      "other_error": res["dropped_err"]},
        "unchanged_or_labelled_after": res["labelled_after"], "OK_after": ok_u,
        "changed_without_label": changed,
        "changed_by_old_label": {"OK": res["changed_OK"], "E4": res["changed_E4"], "other_error": res["changed_err"]},
        "E4_after_floor": res["E4_after"],
        "E4_after_carry": res["E4_after"] + res["changed_E4_same_metric"], "E4_after_ceiling": res["E4_after"] + changed - res["changed_OK"]
        - res["changed_err"],
        "precision_after_floor": f"{ok_u}/{ka} = {ok_u / ka:.3f}" if ka else "-",
        "precision_after_ceiling": f"{ok_u + changed}/{ka} = {(ok_u + changed) / ka:.3f}" if ka else "-",
        "precision_after_carry": f"{carry}/{ka} = {carry / ka:.3f}" if ka else "-",
        "precision_after_known_only": f"{ok_u}/{res['labelled_after']} = {ok_u / res['labelled_after']:.3f}"
        if res["labelled_after"] else "-",
        "hib_flips": res["hib_flip"], "hib_set_to_null": res["hib_to_null"], "metric_renamed": res["split"],
        "rows_passed_before": res["rows_before"], "rows_passed_after": res["rows_after"],
        "rows_failed_by_layer": res["failed_rows"],
    }
    return out


def paired(cells: list[dict], boot: int = 2000, seed: int = 178) -> dict:
    """Precision (OK / kept) before and after over the same cells, and the paired change with a 95% interval.

    The interval is a percentile bootstrap that resamples cells (n = len(cells)) and keeps each cell's before and
    after outcome together. It treats the cells as independent draws and the run as fixed (one run, not the
    run-to-run spread). A cell with an unlabelled kept row after the layer counts as not OK (floor)."""
    import random

    def prec(cs, key_k, key_ok):
        k = sum(c[key_k] for c in cs)
        return (sum(c[key_ok] for c in cs) / k) if k else None

    pb, pa = prec(cells, "kept_before", "ok_before"), prec(cells, "kept_after", "ok_after")
    out = {"n_cells": len(cells), "kept_before": sum(c["kept_before"] for c in cells),
           "kept_after": sum(c["kept_after"] for c in cells), "unlabelled_after": sum(c["unlabelled_after"] for c in cells),
           "ok_before": sum(c["ok_before"] for c in cells), "ok_after": sum(c["ok_after"] for c in cells),
           "precision_before": pb, "precision_after": pa}
    if pb is None or pa is None:
        return {**out, "change": None, "ci95": None}
    rng, diffs = random.Random(seed), []
    for _ in range(boot):
        cs = [cells[rng.randrange(len(cells))] for _ in cells]
        x, y = prec(cs, "kept_before", "ok_before"), prec(cs, "kept_after", "ok_after")
        if x is not None and y is not None:
            diffs.append(y - x)
    diffs.sort()
    lo, hi = (diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]) if diffs else (None, None)
    return {**out, "change": pa - pb, "ci95": [lo, hi],
            "yield_before": out["ok_before"] / len(cells), "yield_after": out["ok_after"] / len(cells)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--detail", action="store_true")
    ap.add_argument("--emit", type=Path, help="write the changed rows that have no label (JSONL, blind: no run, no old label)")
    ap.add_argument("--named", choices=("all", "any"), default=metrics.NAMED,
                    help="metric check: all tokens or any token of the metric must be in the header path or caption")
    a = ap.parse_args(argv)
    metrics.NAMED = a.named
    runs = a.runs or [HERE / "runs" / n for n in DEFAULT_RUNS]
    sample, pool, gcodes = score.load_sample(), score.load_pool(), gate_codes()
    chunks = {(s["chunk"]["arxiv_id"], s["chunk"]["ref"]): s["chunk"] for s in sample}
    allres, alldetail, todo = {}, {}, []
    for d in runs:
        cells: list[dict] = []
        res, detail = score_one(sample, score.load_run(d), pool, gcodes, chunks, todo, cells)
        allres[d.name] = {**table(res), "paired": paired(cells)}
        alldetail[d.name] = detail
        print(d.name, json.dumps(allres[d.name]))
    if a.detail:
        for name, det in alldetail.items():
            for ev in det:
                print(name, json.dumps(ev, ensure_ascii=False))
    if a.emit:
        items = score.emit_items(todo)
        with a.emit.open("w") as f:
            for it in items.values():
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"emit: {len(items)} distinct rows need a label -> {a.emit}")
    if a.json:
        a.json.write_text(json.dumps(allres, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
