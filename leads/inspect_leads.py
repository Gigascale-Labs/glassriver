"""Inspect leads for the evals catalog (GB 11). Two steps.

  python3 leads/inspect_leads.py build    Write research/inspect-leads.json from the evals ledger. No network, no cost.
  python3 leads/inspect_leads.py gate     Gate those leads with the local model that gpu/STATUS.json names. Writes verdicts to the ledger.

The collector (catalog_collect.py, source inspect-evals) puts the leads in the ledger. Re-collect first with
  python3 leads/catalog_collect.py leads/research/catalog-ledgers --backfill --force --source inspect-evals --catalog evals
The gate runs on a local endpoint only. It refuses any model that is not local, so it never calls OpenRouter.
Set GLASSBAY_DIR to a glassbay checkout. Gate config: research/inspect-gate.json.
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

LEADS = Path(__file__).resolve().parent
LEDGER = LEADS / "research/catalog-ledgers/evals.json"
OUT = LEADS / "research/inspect-leads.json"
CONFIG = LEADS / "research/inspect-gate.json"
SOURCE = "inspect-evals"
TASK = re.compile(r"/UKGovernmentBEIS/inspect_evals/tree/[^/]+/(?:src/inspect_evals|register)/([^/]+)$")


def task_name(links):
    """The Inspect task directory, as `inspect_evals/<dir>`, from the Code link, else ''."""
    match = TASK.search(links.get("Code", ""))
    return "inspect_evals/" + match[1] if match else ""


def build(ledger_path=LEDGER, out=OUT):
    records = json.loads(Path(ledger_path).read_text())["candidates"]
    rows = []
    for key, record in records.items():
        if SOURCE not in record["sources"]:
            continue
        gate = record.get("gate", {})
        rows.append({"key": key, "name": record["name"], "inspect_task": task_name(record["links"]), "links": record["links"],
                     "state": record["reason"], "gated": gate.get("verdict", "")})
    rows.sort(key=lambda r: r["key"])
    data = {"note": "Inspect Evals leads (GB 11). state is the ledger reason. gated is the gate verdict, empty when unjudged. Rebuild with: python3 leads/inspect_leads.py build",
            "source": SOURCE, "count": len(rows), "unjudged": sum(r["state"] == "candidate" and not r["gated"] for r in rows), "leads": rows}
    Path(out).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def local_target(status_path, config):
    """(model, base_url) of the served model. Refuses a model that the config does not allow, or a non-local URL."""
    status = json.loads(Path(status_path).read_text())
    url = status["base_url"].rstrip("/")
    if not re.match(r"http://(127\.0\.0\.1|localhost)[:/]", url):
        raise SystemExit(f"Refused: {url} is not a local endpoint.")
    return status["model"], url


def gate(ledger_path=LEDGER, config_path=CONFIG, status=None):
    config = json.loads(Path(config_path).read_text())
    model, url = local_target(status or config["status_file"], config)
    os.environ["GATE_LOCAL_MODELS"] = f"{model}={url}"  # Before openrouter is imported: the local model, and only it.
    sys.path.insert(0, str(LEADS))
    import catalog_gate
    ledger = json.loads(Path(ledger_path).read_text())
    only = {k for k, r in ledger["candidates"].items() if SOURCE in r["sources"]}
    day = str(dt.date.today())
    try:
        cost, rows = catalog_gate.gate_ledger("evals", ledger, day, [model], config["budget_usd"], config["count"], workers=config["workers"],
                                              only=only, checkpoint=lambda: Path(ledger_path).write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n"))
    finally:
        Path(ledger_path).write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")
    print(f"gate evals (inspect): {sum(v == 'in' for _, v, _ in rows)} in, {sum(v == 'out' for _, v, _ in rows)} out, of {len(only)} Inspect leads, model {model}, USD {cost:.3f}")
    build(ledger_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["build", "gate"])
    args = parser.parse_args()
    if args.step == "build":
        data = build()
        print(f"{data['count']} Inspect leads, {data['unjudged']} unjudged -> {OUT}")
    else:
        gate()
