"""Catalog gate jobs (glassbay #23). Each item runs the production gate, leads/catalog_gate.gate_lead, with the local model.

No ledger and no database is written. A verdict goes to results/<job>.jsonl. Set GLASSBAY_DIR before the import."""
import json
import os
import subprocess
import threading
from pathlib import Path

import catalog_gate
import openrouter
from catalog_collect import known_urls, rank
from common import canonical

from gpuq.runner import Deferred, Job

ROOT = Path(__file__).resolve().parent.parent
LEDGERS = ROOT / "leads/research/catalog-ledgers"
MODEL = "nvidia/Qwen3.6-35B-A3B-NVFP4"  # The GB 23 bake-off winner.
# Verdicts of other runs that are not on origin/main yet. Read only. A lead judged there is not judged again.
OTHER_LEDGERS = [Path("/home/stephen/glassland/wt/gb11-gate-w4/leads/research/catalog-ledgers")]
LISTED_PASSED = 100  # Names of passed leads in the prompt. All of them could pass the context limit of the server.
DEFERRALS = 2
# The commit of the gate code that judges. It goes into every result row.
CODE = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def ledger(catalog, folder=LEDGERS):
    return json.loads((Path(folder) / f"{catalog}.json").read_text())["candidates"]


def merged_ledger(catalog):
    records = ledger(catalog)
    for folder in OTHER_LEDGERS:
        if not (folder / f"{catalog}.json").exists():
            continue
        for key, other in ledger(catalog, folder).items():
            if "gate" in other and key in records and "gate" not in records[key]:
                records[key]["gate"] = other["gate"]
    return records


def complete(record):
    """A lead with a paper and a release (the first key of rank())."""
    return not rank({"key": "", **record})[0]


def open_leads(want_complete):
    """Open leads with no gate verdict, best first, as the gate picks them (catalog_gate.gate_ledger)."""
    known = known_urls()
    rows = []
    for catalog in catalog_gate.PAGES:
        for key, record in merged_ledger(catalog).items():
            if record.get("review") != "agent" or record.get("reason") != "candidate" or "gate" in record or "attempts" in record:
                continue
            if {canonical(u) for u in record["links"].values()} & known or complete(record) != want_complete:
                continue
            rows.append({"id": f"{catalog}|{key}", "catalog": catalog, "lead": {"key": key, **record}})
    rows.sort(key=lambda r: rank(r["lead"]))
    return rows


def use_local(ep):
    """Point the gate at the served model and nowhere else. It never has an OpenRouter key."""
    os.environ.pop("OPENROUTER_API_KEY", None)
    os.environ["GATE_LOCAL_MODELS"] = f"{ep['model']}={ep['base_url']}"
    os.environ.setdefault("LLM_TIMEOUT", "900")
    if not openrouter.local_url(ep["model"]):
        raise RuntimeError("refused: the model is not local")


def recorded_send(calls, extra=None, post=None):
    """openrouter.post that keeps every raw answer in `calls`."""
    def send(body):
        result = (post or openrouter.post)({**body, **(extra or {})})
        choice = result["choices"][0]
        message = choice["message"]
        # "continued" is the second request of a bounded answer (catalog_gate.bounded_think). The first one was cut by design.
        calls.append({"finish": choice.get("finish_reason"), "usage": result.get("usage"), "temperature": body.get("temperature"),
                      "continued": bool(body.get("continue_final_message")), "content": message.get("content") or "",
                      "reasoning": message.get("reasoning_content") or message.get("reasoning")})
        return result
    return send


class GateJob(Job):
    model = MODEL
    fetchers = 8  # pages.Pages keeps the gap per host, so this is at most one request per host at a time.
    calls_per_item = 1.2

    def __init__(self, name, items, pages, folder, raw_folder, note="", sec_per_item=None, rate_source="not measured"):
        self.name, self._items, self.pages, self.note = name, items, pages, note
        self.folder, self.raw = Path(folder), Path(raw_folder)
        self.raw.mkdir(parents=True, exist_ok=True)
        self.sec_per_item, self.rate_source = sec_per_item, rate_source
        self.lock = threading.Lock()
        self.deferred = {}
        self._passed = None

    def items(self):
        return self._items()

    def passed(self, catalog):
        """Names of the leads that passed, so the judge does not list them twice (as gate_ledger does)."""
        with self.lock:
            if self._passed is None:
                self._passed = {c: [r.get("name", k) for k, r in merged_ledger(c).items() if r.get("gate", {}).get("verdict") == "in"]
                                for c in catalog_gate.PAGES}
                for path in (self.folder / "results").glob("gb23-*.jsonl"):
                    for line in path.read_text().splitlines():
                        try:
                            row = json.loads(line)
                            if row["verdict"] == "in":
                                self._passed[row["catalog"]].append(row["name"])
                        except (ValueError, KeyError):
                            continue
            return self._passed[catalog][-LISTED_PASSED:]

    def add_passed(self, catalog, name):
        with self.lock:
            self._passed[catalog].append(name)

    def prepare(self, item):
        """Fetch the pages ahead of the model."""
        self.pages.start()
        catalog_gate.read_pages(item["lead"], self.pages.read)
        if self.pages.transient():
            self.deferred[item["id"]] = self.deferred.get(item["id"], 0) + 1
            if self.deferred[item["id"]] <= DEFERRALS:
                raise Deferred("a page failed for now")
        return item

    def verdict(self, item, ep):
        use_local(ep)
        calls = []
        lead, catalog = item["lead"], item["catalog"]
        try:
            out = catalog_gate.gate_lead(catalog, lead, [ep["model"]], read=self.pages.read,
                                         send=recorded_send(calls), listed=self.passed(catalog))
        except RuntimeError as error:
            if "context length" not in str(error):
                raise
            out = catalog_gate.gate_lead(catalog, lead, [ep["model"]], read=self.pages.read, send=recorded_send(calls))
        return out, calls

    def run(self, item, ep):
        out, calls = self.verdict(item, ep)
        lead, catalog = item["lead"], item["catalog"]
        with self.lock:
            with open(self.raw / f"{self.name}.jsonl", "a") as f:
                f.write(json.dumps({"id": item["id"], "calls": calls}) + "\n")
        name = lead.get("name", lead["key"])
        if out["verdict"] == "in":
            self.add_passed(catalog, name)
        judge = out["judges"][-1] if out["judges"] else {}
        think_cut = sum(c["continued"] for c in calls)
        return {"catalog": catalog, "key": lead["key"], "name": name, "verdict": out["verdict"], "reason": out["reason"],
                "why": out["why"], "quote": out.get("quote", ""), "reputable": judge.get("reputable"), "attempts": judge.get("attempts", 0),
                "calls": len(calls), "think_cut": think_cut, "cut": sum(c["finish"] == "length" for c in calls) - think_cut,
                "think_tokens": catalog_gate.THINK_TOKENS.get(ep["model"]), "code": CODE,
                "output_tokens": sum((c["usage"] or {}).get("completion_tokens", 0) for c in calls)}
