"""Preflight checks for the discovery job: the 30-day budget and the entries in open pull requests.

Usage: python3 scripts/guard.py budget            (needs GITHUB_RUN_ID, MAX_USD, RUN_USD)
       python3 scripts/guard.py pending-entries   (writes RUNNER_TEMP/pending-entries.json)
"""
import base64
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from entries import validate_entry

WORKFLOW = "discover.yml"


def reserve(runs, run_id, limit, per_run):
    """Charge every attempt in the window the full run budget, even failed and skipped ones."""
    if run_id not in {r["id"] for r in runs} or any(r["run_attempt"] < 1 for r in runs):
        raise ValueError("Incomplete workflow accounting")
    amount = round(per_run * sum(r["run_attempt"] for r in runs), 4)
    if amount > limit:
        raise ValueError(f"Rolling 30-day reservations USD {amount} exceed limit USD {limit}")
    return amount


def gh(path):
    return json.loads(subprocess.check_output(["gh", "api", "--paginate", "--slurp", "repos/{owner}/{repo}/" + path]))


def budget():
    since = dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=30)
    pages = gh(f"actions/workflows/{WORKFLOW}/runs?created=>={since}&per_page=100")
    runs = [r for page in pages for r in page["workflow_runs"]]
    if len({r["id"] for r in runs}) != pages[0]["total_count"]:
        raise ValueError("Truncated workflow history")
    amount = reserve(runs, int(os.environ["GITHUB_RUN_ID"]), float(os.getenv("MAX_USD") or "10"), float(os.environ["RUN_USD"]))
    print("Reserved USD", amount)


def pending():
    """Catalog entries in open pull requests."""
    rows = []
    for page in gh("pulls?state=open&per_page=100"):
        for pr in page:
            files = [f for batch in gh(f"pulls/{int(pr['number'])}/files?per_page=100") for f in batch]
            if len(files) >= 3000:
                raise ValueError("Incomplete PR diff")
            for f in files:
                if f["status"] == "removed" or not re.fullmatch(r"catalogs/[a-z]+/[a-z0-9-]+\.json", f["filename"]):
                    continue
                row = json.loads(base64.b64decode(gh("git/blobs/" + f["sha"])[0]["content"]))
                validate_entry(row, f["filename"].split("/")[1])
                rows.append(row)
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "budget":
        budget()
    elif sys.argv[1] == "pending-entries":
        (Path(os.environ["RUNNER_TEMP"]) / "pending-entries.json").write_text(json.dumps(pending()))
    else:
        raise ValueError("Unknown check")
