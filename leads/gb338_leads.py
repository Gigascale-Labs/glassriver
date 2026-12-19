"""GB 338: add leads for empty Safety map cells to the catalogue ledgers, then gate the new leads only.

  GLASSBAY_DIR=<glassbay worktree on staging> GPU_PRIORITY=-30 python3 leads/gb338_leads.py leads/research/gb338-leads.json [--gate] [--day YYYY-MM-DD] [--workers 16]

The input is a JSON list of {catalog, risk, name, url, released?, snippet?}. `risk` is the map risk kind. It becomes the lead's tag, so the Safety map links the lead to that row.
A lead is skipped when an entry, a candidate (glassbay catalogs/, catalogs/_candidates/) or a ledger record has its URL, GitHub repo, Hugging Face repo or arXiv id
(a Paper link counts here, because a lead here is one release), or its normalised name. The batch itself is deduplicated the same way.
--gate judges the new leads with the local model of gpu/STATUS.json (USD 0, never OpenRouter). One writer per ledger: run this script alone.
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from catalog_collect import key_of, merge
from common import canonical
from entries import LEADS

LEDGERS = LEADS / "research" / "catalog-ledgers"
SOURCE = {"id": "gb338", "kind": "manual", "review": "agent"}
LABEL = (("github.com/", "Code"), ("huggingface.co/datasets/", "Dataset"), ("huggingface.co/", "Weights"), ("arxiv.org/", "Paper"))


def norm(text):
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKC", str(text or "")).lower())


def keys(url):
    """Identity keys of one URL: the URL, a GitHub repo, a Hugging Face repo, an arXiv id."""
    u = re.sub(r"^https?://(www\.)?", "", str(url or "").strip().lower()).split("#")[0].split("?")[0].rstrip("/")
    u = re.sub(r"\.git$", "", u)
    if not u:
        return set()
    out = {"u:" + u}
    for pattern, tag in ((r"github\.com/([^/]+/[^/]+)", "gh:"), (r"huggingface\.co/(?:datasets/|spaces/)?([^/]+/[^/]+)$", "hf:"), (r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", "arxiv:")):
        match = re.match(pattern, u)
        if match:
            out.add(tag + match[1])
    return out


def record_keys(name, links):
    out = {k for u in links.values() for k in keys(u)}
    return out | ({"n:" + norm(name)} if len(norm(name)) >= 6 else set())


def known(glassbay, ledgers):
    """{key: where} over glassbay entries and candidates and every ledger record."""
    index = {}
    root = Path(glassbay) / "catalogs"
    for path in sorted(root.glob("*/*.json")) + sorted(root.glob("_candidates/*/*.json")):
        try:
            row = json.loads(path.read_text())
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("links"), dict):
            for key in record_keys(row.get("name"), row["links"]):
                index.setdefault(key, str(path.relative_to(root)))
    for catalog, ledger in ledgers.items():
        for key, record in ledger.get("candidates", {}).items():
            for k in record_keys(record.get("name"), record.get("links", {})):
                index.setdefault(k, f"ledger:{catalog}")
    return index


def to_lead(row):
    """The ledger lead of one input row, or None when the row has no name, no https URL or no catalogue."""
    if not isinstance(row, dict) or not row.get("name") or not row.get("catalog") or not str(row.get("url", "")).startswith("https://"):
        return None
    label = next((lab for part, lab in LABEL if part in row["url"]), "Project")
    meta = {"tags": [row["risk"]] if row.get("risk") else [], "released": row.get("released"), "snippet": row.get("snippet") or ""}
    return {"source": SOURCE["id"], "name": str(row["name"]), "links": {label: canonical(row["url"])}, "details": {}, "lead": meta}


def collect(rows, ledgers, glassbay, day):
    """Add the new leads to the ledgers (a dict catalogue -> ledger). Returns ({catalogue: [keys]}, skip counts)."""
    index = known(glassbay, ledgers)
    new, skipped = {}, {"bad row": 0, "duplicate": 0}
    for row in rows:
        lead = to_lead(row)
        if lead is None or row["catalog"] not in ledgers:
            skipped["bad row"] += 1
            continue
        ks = record_keys(lead["name"], lead["links"])
        if ks & index.keys():
            skipped["duplicate"] += 1
            continue
        for k in ks:
            index[k] = "batch"
        key = key_of(lead)
        record = ledgers[row["catalog"]].setdefault("candidates", {}).setdefault(key, {})
        merge(record, lead, day, SOURCE)
        record["reason"] = "candidate"
        new.setdefault(row["catalog"], []).append(key)
    return new, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("leads", type=Path)
    parser.add_argument("--day", default=str(dt.date.today()))
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    glassbay = os.environ.get("GLASSBAY_DIR") or sys.exit("set GLASSBAY_DIR")
    rows = json.loads(args.leads.read_text())
    paths = {p.stem: p for p in LEDGERS.glob("*.json")}
    ledgers = {c: json.loads(p.read_text()) for c, p in paths.items()}
    new, skipped = collect(rows, ledgers, glassbay, args.day)
    for catalog in new:
        paths[catalog].write_text(json.dumps(ledgers[catalog], indent=1, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows, {sum(map(len, new.values()))} new {({c: len(k) for c, k in new.items()})}, skipped {skipped}")
    if args.gate:
        import catalog_gate
        from glassriver.serving import STATUS_FILE
        status = json.loads(STATUS_FILE.read_text())
        if status.get("status") != "running":
            sys.exit("BLOCKED: gpu/STATUS.json status is " + str(status.get("status")))
        os.environ["GATE_LOCAL_MODELS"] = f"{status['model']}={status['base_url']}"
        # Resumable: judge every input lead that has a ledger record from this source and no verdict yet.
        todo = {}
        for row in rows:
            lead = to_lead(row)
            record = ledgers.get(row["catalog"], {}).get("candidates", {}).get(key_of(lead)) if lead else None
            if record and SOURCE["id"] in record.get("sources", []) and "gate" not in record and record.get("reason") == "candidate":
                todo.setdefault(row["catalog"], []).append(key_of(lead))
        for catalog, ks in todo.items():
            save = lambda c=catalog: paths[c].write_text(json.dumps(ledgers[c], indent=1, ensure_ascii=False) + "\n")
            view = {"candidates": {k: ledgers[catalog]["candidates"][k] for k in ks}}
            spent, verdicts = catalog_gate.gate_ledger(catalog, view, args.day, [status["model"]], 1.0, len(ks), only=set(ks), checkpoint=save, workers=args.workers)
            save()
            print(f"gate {catalog}: {sum(v == 'in' for _, v, _ in verdicts)} in, {sum(v == 'out' for _, v, _ in verdicts)} out of {len(ks)} new, USD {spent}")


if __name__ == "__main__":
    main()
