# glassriver

Safety eval results from arXiv papers, as a SQLite database. One row is one
number a paper reports: a model, on an eval, under an optional attack and
guardrail, with its metric, grader, setting and source location.
largeagentsystems.org shows the rows at `/results`.

Nobody re-runs these evaluations. Each row says what a paper reports, and
points at the table or sentence it came from.

## Pipeline

```
ingest       las-new-papers data/raw/*.jsonl.gz -> corpus          CPU
prefilter    keywords OR embedding similarity, title + abstract     CPU
gate         LLM yes/no on title + abstract  (prompts/gate.md)      GPU
fetch        arXiv e-print (LaTeX), PDF fallback; 1 request / 3 s   network
chunk        tables, figure captions, paragraphs; keep top 16       CPU
extract      LLM, one call per chunk, JSON schema  (extract.md)     GPU
verify       deterministic checks, then LLM judge  (judge.md)       GPU
consolidate  name keys, embedding candidates, LLM confirm           CPU + GPU
export       results_export view -> data/results.json               CPU
```

Every stage is resumable. It works only on rows the previous stage finished
and it has not.

| File | Holds | Committed |
|---|---|---|
| `data/glassriver.sqlite` | papers with results, results, entities, aliases, merge decisions | yes |
| `data/results.json` | the export the site syncs | yes |
| `data/work/work.sqlite` | corpus, gate decisions, chunks | no |
| `data/work/sources/` | arXiv downloads | no |

`glassriver/schema.sql` defines the published database. Its `results_export`
view is the contract with the site's `lib/results-schema.ts`.

## Run

```sh
uv sync
uv run glassriver ingest
uv run glassriver prefilter
# Start the extractor model (any OpenAI-compatible server; config.yaml).
uv run glassriver gate
uv run glassriver fetch
uv run glassriver chunk
uv run glassriver extract
# Start the judge model.
uv run glassriver verify
uv run glassriver consolidate
uv run glassriver export
uv run glassriver status
```

Local models are served by `~/resim/serve` scripts. The extractor is
`serve_qwen.sh` (Qwen3-30B-A3B-Instruct-2507-FP8, both GPUs). The judge is
the gemma-3-27b profile. Only one fits at a time. Port 8000 is often taken,
so `config.yaml` uses 8100:

```sh
cd ~/resim/serve && PORT=8100 ./serve_qwen.sh
```

### API prototyping

`stage_endpoint` in `config.yaml` picks the endpoint for each LLM stage.
The `api_*` endpoints use OpenRouter (`OPENROUTER_API_KEY` in `.env`, which
git ignores). Spend is capped:

- `usd_cap` is a hard cap over all runs. The ledger is `data/work/spend.json`.
- Before each call the client reserves the worst-case cost. A call that
  would pass the cap is not sent.
- `usd_account_floor` keeps that much OpenRouter credit unspent.
- Every call logs its token usage to `data/work/logs/api_calls.jsonl`.

OpenRouter refuses a request (HTTP 402, `in_flight_budget_exhausted`) when
the in-flight requests could exceed the account credit. With a low balance,
set `concurrency: 1`.

## Models and rubrics

The extractor and the judge are different model families, so the judge does
not repeat the extractor's misreadings.

| Use | File | Decides |
|---|---|---|
| Scope | `prompts/scope.md` | what counts as a safety result; shared by every prompt |
| Gate | `prompts/gate.md` | read this paper in full: yes / no |
| Extract | `prompts/extract.md` | rows from one excerpt; copy numbers, never compute |
| Judge | `prompts/judge.md` | each row: pass / uncertain / fail, by criteria C1–C7 |
| Consolidate | `prompts/consolidate.md` | two names: same entity or not; conservative |

`pass` and `uncertain` rows export. The site flags `uncertain`. `fail` rows
stay in the database with their reason.

### Judge agreement

`eval/judge_gold.jsonl` holds hand-labelled rows. `uv run glassriver
judge-eval` runs the current judge on them and reports agreement, Cohen's
kappa and every disagreement. Run it after any change to `judge.md` or the
judge model.

## Untrusted input

Paper text is written by third parties and reaches model prompts. Every
prompt says so. A row cannot carry a number that is not in its source
excerpt: `verify` checks that before the judge sees it. Archives extract with
tarfile's `data` filter, and `\input` cannot leave the archive.

## Tests

```sh
uv run --group dev pytest
```
