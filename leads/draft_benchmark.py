"""Compare drafting models on the same frozen shortlists. Spends money: every model has its own hard budget.

Each model starts from a copy of the same ledgers, gets the same prompt and the same fetch tool, and its drafts go
through the same validator, critic and evidence check as the scheduled job. The script writes one folder per model
(drafts, logs) and a results.json and results.md that list cost, turns, fetches, drafts, rejections and every issue.
Usage:
  OPENROUTER_API_KEY=... python3 scripts/draft_benchmark.py LEDGERS OUT --model anthropic/claude-haiku-5.5=0.2 \\
      --model moonshotai/kimi-k3.1-pro=0.4 [--limit 3] [--claude-cli 0.5]
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import catalog_check
import catalog_discover


def run(name, ledgers, out, **options):
    folder = out / name.replace("/", "__")
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "ledgers").mkdir(parents=True)
    for path in ledgers.glob("*.json"):
        shutil.copy(path, folder / "ledgers" / path.name)
    (folder / "pending-entries.json").write_text("[]")
    started = time.time()
    try:
        stats = catalog_discover.draft(folder, **options)
        stats["error"] = None
    except Exception as error:  # Record the failure and go on to the next model.
        stats = {"error": f"{type(error).__name__}: {error}"[:400]}
        report = folder / "report.json"
        stats["cost_usd"] = json.loads(report.read_text()).get("cost_usd") if report.exists() else None
    stats["seconds"] = round(time.time() - started)
    stats["name"] = name
    stats["drafts"] = catalog_check.score_proposals(folder) if (folder / "proposals").exists() else []
    return stats


def table(results):
    lines = ["| Model | Cost USD | Turns | Fetches | Valid drafts | Pass all checks | Rejections | Invalid | Stopped or error |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        cost = r.get("cost_usd")
        lines.append(f"| {r['name']} | {cost:.4f} |" if isinstance(cost, (int, float)) else f"| {r['name']} | unknown |")
        lines[-1] += (f" {r.get('turns', '')} | {r.get('fetches', '')} | {len(r['drafts'])} | {sum(d['passes'] for d in r['drafts'])} |"
                      f" {r.get('rejections', '')} | {len(r.get('invalid', []))} | {r.get('error') or r.get('stopped') or ''} |")
    lines.append("")
    for r in results:
        lines.append(f"## {r['name']}")
        for d in r["drafts"]:
            lines.append(f"- `{d['draft']}` {d['name']} ({d['kind']}): {'passes' if d['passes'] else 'fails'}. "
                         f"Critic: {d['critic'] or 'none'}. Evidence: {d['evidence'] or 'none'}.")
        for item in r.get("invalid", []):
            lines.append(f"- invalid: {item}")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ledgers", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", action="append", default=[], help="OpenRouter model=budget in USD")
    parser.add_argument("--claude-cli", type=float, help="Also run the Claude Code backend with this budget")
    parser.add_argument("--limit", type=int, default=3, help="Leads per catalog")
    parser.add_argument("--catalog", action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for spec in args.model:
        model, budget = spec.rsplit("=", 1)
        results.append(run(model, args.ledgers, args.out, backend="openrouter", model=model, budget=float(budget),
                           catalogs=args.catalog, limit=args.limit))
        print(table(results[-1:]).split("\n")[2])
    if args.claude_cli:
        results.append(run("claude-code-cli", args.ledgers, args.out, backend="claude", budget=args.claude_cli,
                           catalogs=args.catalog, limit=args.limit))
    (args.out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
    (args.out / "results.md").write_text(table(results) + "\n")
    print(table(results))


if __name__ == "__main__":
    main()
