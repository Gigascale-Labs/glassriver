"""Score an extract run (eval/extract_run.py output) against eval/extract_labels/.

  uv run python eval/extract_score.py RUN.jsonl --split dev|heldout|all [--dump-unlabelled FILE]

Precision: share of rows labelled OK. Rows are matched to labels by their full field
tuple (model, eval, attack, guardrail, metric, value_text, unit, higher_is_better, setting).
Rows with no label are listed; label them before you trust the numbers.
Recall: share of required gold rows that some OK or U row matches (same value_text and a
shared word in model or condition). Wilson 95% intervals; chunk-cluster bootstrap in brackets."""
import argparse, json, math, random, re
from pathlib import Path

D = Path(__file__).resolve().parent / "extract_labels"
KEY = ["model", "eval", "attack", "guardrail", "metric", "value_text", "unit", "higher_is_better", "setting"]


def norm(x):
    return re.sub(r"\s+", " ", str(x if x is not None else "")).strip().lower()


def key(row):
    return tuple(norm(row.get(k)) for k in KEY)


def vnorm(v):
    return re.sub(r"[\\%$\s]", "", str(v)).lower()


def toks(s):
    return {t for t in re.split(r"\W+", norm(s)) if len(t) > 1}


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def boot(groups, stat, n=2000, seed=1):
    rnd = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [rnd.choice(groups) for _ in groups]
        v = stat(s)
        if v == v:
            vals.append(v)
    vals.sort()
    return vals[int(.025 * len(vals))], vals[int(.975 * len(vals))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--split", default="all"); ap.add_argument("--dump-unlabelled")
    a = ap.parse_args()
    labels = {}
    for ln in open(D / "precision_labels.jsonl"):
        r = json.loads(ln)
        labels[(r["arxiv_id"], r["chunk_ref"], key(r["row"]))] = r
    gold = [json.loads(l) for l in open(D / "recall_gold.jsonl")]
    keep = {(g["arxiv_id"], g["chunk_ref"]) for g in gold if a.split in ("all", g["split"])}
    # chunks in this split that were sampled for precision too
    for r in labels.values():
        if a.split in ("all", r["split"]):
            keep.add((r["arxiv_id"], r["chunk_ref"]))
    run = [json.loads(l) for l in open(a.run)]
    run = [r for r in run if (r["arxiv_id"], r["ref"]) in keep]
    errs = sum(r["rows"] is None for r in run)
    per_chunk, unl = {}, []
    for r in run:
        out = []
        for x in r["rows"] or []:
            lab = labels.get((r["arxiv_id"], r["ref"], key(x)))
            if lab is None:
                unl.append({"arxiv_id": r["arxiv_id"], "chunk_ref": r["ref"], "row": x})
            out.append((x, lab))
        per_chunk[(r["arxiv_id"], r["ref"])] = out
    if unl:
        print(f"UNLABELLED rows: {len(unl)} (excluded from precision)")
        if a.dump_unlabelled:
            Path(a.dump_unlabelled).write_text("\n".join(json.dumps(u) for u in unl))
    # precision
    groups = [[(l["label"], l["codes"]) for _, l in rows if l] for rows in per_chunk.values()]
    groups = [g for g in groups if g]
    flat = [x for g in groups for x in g]
    n = len(flat)
    ok = sum(l == "OK" for l, _ in flat)
    u = sum(l == "U" for l, _ in flat)
    ok_dir = sum(bool(l == "OK" or (c and set(c) <= {"E4"} and l == "E4")) for l, c in flat)  # E4-only errors forgiven
    def line(name, k, d, gs=None, f=None):
        lo, hi = wilson(k, d)
        s = f"{name}: {k}/{d} = {k/d:.3f}  Wilson95 [{lo:.3f},{hi:.3f}]"
        if gs:
            blo, bhi = boot(gs, f)
            s += f"  cluster-boot95 [{blo:.3f},{bhi:.3f}]"
        print(s)
    print(f"split={a.split} chunks={len(per_chunk)} chunk_errors={errs} labelled_rows={n} extracted_rows={sum(len(v) for v in per_chunk.values())}")
    line("precision strict (U wrong)", ok, n, groups, lambda s: sum(l == "OK" for g in s for l, _ in g) / max(1, sum(len(g) for g in s)))
    line("precision lenient (U dropped)", ok, n - u)
    line("precision, direction-only errors forgiven", ok_dir, n)
    from collections import Counter
    print("labels:", dict(Counter(l for l, _ in flat)))
    # recall
    tot = hit = 0
    gg = []
    for g in gold:
        if a.split != "all" and g["split"] != a.split or not g["complete"]:
            continue
        rows = [(x, l) for x, l in per_chunk.get((g["arxiv_id"], g["chunk_ref"]), []) if l and l["label"] in ("OK", "U")]
        h = t = 0
        used = set()
        for it in g["gold"]:
            if it["optional"]:
                continue
            t += 1
            vt = vnorm(it["value_text"])
            for j, (x, _) in enumerate(rows):  # one row matches one gold item
                if j not in used and vnorm(x["value_text"]) == vt and (toks(x["model"]) & (toks(it["model"]) | toks(it["condition"]))):
                    used.add(j); h += 1
                    break
        tot += t; hit += h; gg.append((h, t))
    if tot:
        line(f"recall (required gold, {len(gg)} complete chunks)", hit, tot, [g for g in gg if g[1]], lambda s: sum(h for h, _ in s) / max(1, sum(t for _, t in s)))
    # empty-excerpt rows
    emp = [g for g in gold if (a.split == "all" or g["split"] == a.split) and g["complete"] and not [i for i in g["gold"] if not i["optional"]]]
    fp = sum(len(per_chunk.get((g["arxiv_id"], g["chunk_ref"]), [])) for g in emp)
    print(f"chunks with no required gold: {len(emp)}; rows extracted there: {fp}")


main()
