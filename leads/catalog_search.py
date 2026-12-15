"""Find new releases on the open web and add them to the ledgers as leads (review: agent, source: web-search).

One search agent per catalog (OpenRouter web search plus the approved-host fetch tool). The script checks every URL it
returns against the Hugging Face, GitHub or arXiv API and drops what does not exist. The scope gate decides scope later.
"""
import datetime as dt
import json

from catalog_collect import known_urls
from common import canonical
import openrouter
from search_benchmark import SCHEMA, check, prompt_for, run_openrouter


class _Probe(Exception):
    pass


def first_tools(prompt, model, budget, rates):
    """The tools the agent loop would offer on its first turn. Sends nothing."""
    seen = {}

    def send(body):
        seen["tools"] = [t.get("function", {}).get("name") or t.get("type") for t in body["tools"]]
        raise _Probe

    old = openrouter.MAX_SEARCHES, openrouter.SEARCHES_PER_TURN
    openrouter.MAX_SEARCHES, openrouter.SEARCHES_PER_TURN = 12, 3  # The values run_openrouter uses.
    try:
        openrouter.agent(prompt, SCHEMA, budget, model=model, send=send, rates=rates)
    except _Probe:
        pass
    finally:
        openrouter.MAX_SEARCHES, openrouter.SEARCHES_PER_TURN = old
    return seen.get("tools") or []


def check_budget(prompt, model, budget, rates):
    """Raise ValueError when the budget cannot buy a web search turn. Name the smallest budget that can, in steps of USD 0.05."""
    if "openrouter:web_search" in first_tools(prompt, model, budget, rates):
        return
    need = next((b / 100 for b in range(5, 1001, 5) if "openrouter:web_search" in first_tools(prompt, model, b / 100, rates)), None)
    raise ValueError(f"USD {budget:.2f} cannot buy a web search turn with {model}. "
                     + (f"Give at least USD {need:.2f} for each catalogue." if need else "No budget up to USD 10 can."))


def label_for(url):
    if "huggingface.co/datasets/" in url:
        return "Dataset"
    if "huggingface.co/" in url:
        return "Weights"
    if "github.com/" in url:
        return "Code"
    if "arxiv.org/" in url:
        return "Paper"
    return "Source"


def ingest(ledger, items, day, known, cutoff="0000-00-00", check_fn=check):
    """Add each search result that exists and is not published. Returns the URLs added or updated."""
    added = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not item.get("url"):
            continue
        url = canonical(str(item["url"]))
        exists, created, note = check_fn(url, cutoff)
        if exists is not True or url in known:
            continue
        record = ledger["candidates"].setdefault(url, {})
        record.setdefault("first", day)
        record.setdefault("reason", "candidate")
        record["last"] = day
        record["name"] = str(item.get("name") or url)[:200]
        record["sources"] = sorted(set(record.get("sources", [])) | {"web-search"})
        record.setdefault("queries", [])
        record["review"] = "agent"
        record["links"] = {label_for(url): url, **record.get("links", {})}
        if item.get("why"):
            record["snippet"] = str(item["why"])[:300]
        if created and "month" not in note:
            record["released"] = created
        added.append(url)
    return added


def search_catalog(catalog, ledger, day, days, per_catalog, model, budget, focus="", run=run_openrouter, check_fn=check, log_path=None):
    """One search agent for one catalog. Returns (cost, URLs added). With log_path, write the report, the stats and the model log."""
    known = known_urls()
    prompt = prompt_for(day, days, per_catalog, known, catalogs=[catalog], focus=focus)
    if run is run_openrouter:
        check_budget(prompt, model, budget, openrouter.price(model))
    report, stats = run(prompt, model, budget)
    cutoff = (dt.date.fromisoformat(day) - dt.timedelta(days=days)).isoformat()
    items = ((report or {}).get("entries") or {}).get(catalog, [])
    added = ingest(ledger, items, day, known, cutoff, check_fn)
    if log_path:
        log_path.write_text(json.dumps({"model": model, "report": report, "returned": len(items) if isinstance(items, list) else 0,
                                        "added": added, "stats": stats}, indent=1, ensure_ascii=False, default=str))
    return stats["cost_usd"] or 0.0, added
