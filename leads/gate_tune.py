"""Score one gate judge (RUBRIC) against hand labels in research/gate-labels.json.

  OPENROUTER_API_KEY=... python3 scripts/gate_tune.py --usd 0.6 [--model anthropic/claude-sonnet-5.5] [--cache DIR]

Prints each lead's label and verdict, the disagreements, and the cost. Leads labelled "either" run but are not scored.
"""
import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import catalog_gate
import openrouter
from common import get
from entries import LEADS, ROOT


def cached_get(folder):
    folder.mkdir(parents=True, exist_ok=True)

    def read(url):
        path = folder / hashlib.sha1(url.encode()).hexdigest()
        if not path.exists():
            path.write_text(get(url))
        return path.read_text()
    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", type=float, required=True)
    parser.add_argument("--model", default="anthropic/claude-sonnet-5.5")
    parser.add_argument("--cache", type=Path, default=Path(".gate-pages"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--set", default="labels", choices=["labels", "heldout", "all"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", type=Path, help="JSON list of lead keys. Run only these leads.")
    args = parser.parse_args()
    data = json.loads((LEADS / "research" / "gate-labels.json").read_text())
    sets = ["labels", "heldout"] if args.set == "all" else [args.set]
    todo = []
    for name in sets:
        for catalog, leads in data[name].items():
            ledger = json.loads((LEADS / "research" / "catalog-ledgers" / f"{catalog}.json").read_text())["candidates"]
            missing = [key for key in leads if key not in ledger]  # A ledger can drop a lead that another lead shadows.
            if missing:
                print(f"{catalog}: {len(missing)} labelled leads not in the ledger: {', '.join(missing)}")
            todo += [(catalog, key, label, ledger[key]) for key, label in leads.items() if key in ledger]
    if args.only:
        keep = set(json.loads(args.only.read_text()))
        todo = [item for item in todo if item[1] in keep]
    read = cached_get(args.cache)
    spent = [0.0]
    lock = threading.Lock()

    def one(item):
        catalog, key, label, lead = item
        with lock:
            left = args.usd - spent[0]
        try:
            # A labelled lead can be an entry by now. Hide its own entry, or the judge calls it a duplicate.
            answer = catalog_gate.judge(args.model, catalog, lead, catalog_gate.read_pages(lead, read), left, hide_self=True)
        except (catalog_gate.OutOfBudget, openrouter.Throttled) as error:  # Score the rest; name the skip.
            print(f"skip {key}: {str(error)[:120]}")
            return None
        with lock:
            spent[0] += answer["cost"]
        return {"catalog": catalog, "key": key, "label": label, **answer, "ok": label == "either" or label == answer["verdict"]}

    try:
        with ThreadPoolExecutor(args.workers) as pool:
            rows = [r for r in pool.map(one, todo) if r]
    except openrouter.ServerDown as error:
        raise SystemExit(f"::error::{error}")
    for r in rows:
        print(f"{'  ' if r['ok'] else 'XX'} {r['label']:6} {r['verdict']:3} {r['reason']:14} {r['key'].split('/', 3)[-1][:60]:60} {r['why'][:140]}")
    spent = sum(r["cost"] for r in rows)
    scored = [r for r in rows if r["label"] != "either"]
    tp = sum(r["label"] == "in" and r["verdict"] == "in" for r in scored)
    fp = sum(r["label"] == "out" and r["verdict"] == "in" for r in scored)
    fn = sum(r["label"] == "in" and r["verdict"] == "out" for r in scored)
    print(f"{args.model}: scored {len(scored)} of {len(todo)}: agree {sum(r['ok'] for r in scored)}, true in {tp}, false in {fp}, "
          f"missed in {fn}. USD {spent:.3f}")
    if args.out:
        args.out.write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
