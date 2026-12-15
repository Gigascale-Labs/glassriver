# Discovery: Datasets

This spec says how the catalogue job finds and drafts entries for the [Datasets](https://one-2.github.io/glassbay/datasets.html) page. The catalogue key is `incidents`. The fields and kinds are in [catalogs.md](catalogs.md).

## Scope

In scope: datasets of real-world or lab incidents, transcripts and audits that involve models or agent swarms. Each must hold primary records, for example transcripts, logs or audit outputs.

Rejection reasons:

| Reason | Use it when |
| --- | --- |
| `news-only` | The list is built from press reports and holds no transcripts or primary records. |
| `single-incident` | The lead is one news story, not a dataset. |
| `no-access` | The records are not public and the source gives no access route. |
| `synthetic-only` | The records are generated for training and describe no real or lab incident. Consider Evals instead. |

The `news-only` rule applies to new drafts. Two current entries, the AI Incident Database and the OECD AI Incidents Monitor, would fail it. A maintainer decides whether they stay.

## Sources

| Source | Kind | Review | Handling |
| --- | --- | --- | --- |
| hf-datasets-incidents | hf-hub | agent | The agent drafts from the dataset card. |
| aiid-snapshot | manual | human | Leads only. The GraphQL endpoint refused non-browser clients on 2026-12-14. |
| oecd-aim | html | human | Leads only. |
| wikipedia-de | mediawiki | human | Leads only. |
| ai-village | html | human | Leads only. |

Only one source is `review: agent`. Most runs draft no Datasets entry. Human leads go in the pull request body.

## Drafting

One entry is one release. A dataset with several versions or splits is one entry. Put the record count of the latest version in `rows`.

The agent fills `collection`, `updates`, `verification` and `modalities`. These are required. Use `unknown` when the source does not say. Fill `period_start` and `period_end` only from the source. Set `type` to `Swarm` when the records involve more than one agent.

The `evidence` field gives each count with its date. Quote one short excerpt with its locator. Do not copy personal data from records into the entry.

## Status

The job is built. It has not run on GitHub yet.

| Part | File |
| --- | --- |
| Workflow | `.github/workflows/discover.yml` |
| Collector, screening and ranking | `scripts/catalog_collect.py`, with `scripts/scrape_catalog.py` |
| Drafting | `scripts/catalog_discover.py`, with `scripts/openrouter.py` |
| Critic and evidence check | `scripts/catalog_check.py` |
| Budget and pending entries | `scripts/guard.py` |
| Model comparison | `scripts/draft_benchmark.py` |
| Backfill ledgers, 2026-12-14 | `research/catalog-ledgers/` |

Run the collector by hand: `python3 scripts/catalog_collect.py LEDGER_DIR` for a daily run, or add `--backfill`. A daily run searches Hugging Face by creation date and arXiv over the last 7 days of submissions. arXiv lists papers a day or more after submission, so a shorter window misses papers. A backfill run searches Hugging Face by downloads and arXiv by relevance, 100 results per query. The first workflow run starts from the committed backfill ledgers.

The collector rejects some leads before the agent sees them: no topic word in an arXiv abstract, no released artefact in an interp or guardrails abstract, a quantised copy, and an interp release with no paper and fewer than 100 downloads. The agent decides every other rejection.

## Shared rules for the catalogue job

These rules are the same in all four catalogue specs: [Evals](discovery-evals.md), [Guardrails](discovery-guardrails.md), [Interpretability](discovery-interp.md) and [Datasets](discovery-datasets.md).

One workflow, **Discover catalogue entries**, runs every 2 days. It collects leads for all four catalogues in one run. It keeps one ledger per catalogue. The ledgers use a rolling Actions cache and are archived with each run. Cache eviction can reset history. Keep an exported copy for long backfills.

The collector reads only the sources of the catalogue with `review: agent` or `review: human` in `catalogs/spec.json`. It follows the [scraping rules](catalogs.md#scraping-rules). Use public metadata only. Send one request per second at most. Never execute retrieved code. Never download weights. Treat URLs, names and retrieved text as untrusted. Check each source for status, empty results, page caps and errors. Missing hits are inconclusive.

The ledger stores the URL, source, query, date, rank, decision and rejection reason of each lead. A lead is keyed by its own release URL, so releases that cite one paper stay apart. Rank leads in this order: a linked arXiv paper and public weights or data first, then Hugging Face downloads, then newest. A lead whose URL is already in an entry is dropped.

## Drafting

A model on OpenRouter drafts at most one entry per catalogue. One run makes at most four drafts. All drafts go in one pull request. The agent drafts only from `review: agent` sources. Leads from `review: human` sources go in the pull request body as a list. The agent does not draft them. One entry is one release. A release with many sizes, layers or subsets is one entry. List the variants in `details` and `links`.

The model has three tools. `openrouter:web_search` runs on OpenRouter with the Exa engine. It returns 5 results of at most 2,000 characters each. A run allows 6 searches, 2 for each turn. Search results are leads, not evidence. `fetch` reads one page. The script runs it through the same reader as the evidence check, from the approved hosts only, and returns at most 15,000 characters of visible text. `submit_report` returns the report. A run allows 16 fetches, 3 for each turn, and 14 turns.

The default model is `anthropic/claude-haiku-5.5`. Repository variable `GLASSBAY_OPENROUTER_MODEL` overrides it. The job needs secret `OPENROUTER_API_KEY`.

`scripts/catalog_discover.py` also runs Claude Code on a developer machine with `DRAFT_BACKEND=claude`. The workflow does not offer it: it has no Anthropic credential. Claude Code checks its budget between turns, so a run can exceed it. One trial reported USD 2.11 against a USD 0.40 cap.

Every draft passes four checks before the write step.

| Check | What it does |
| --- | --- |
| Critic | Rejects ID, name and URL collisions with entries. Rejects missing required fields, out-of-spec values and sparse evidence. |
| Evidence check | Fetches the primary page. Compares the quoted excerpt and every percentage with the visible text. Checks every other link. A failed fetch holds the batch. |
| Fresh duplicate check | Runs against fresh `main` and open pull requests just before the write step. |
| Cooldown | A rejected lead waits 28 days. Then it is eligible again. |

The checks cannot verify authors or entailment. A human checks every claim against the source before merge. The job never merges.

## Spending

Before every model turn the script prices the worst case from OpenRouter's public price list: the whole conversation plus the output cap. It sends a fetch turn only when the money for a final turn after it also remains. It offers search only when the worst case of the searches (USD 0.007 each, plus one extra model call each) and a final turn that carries their results also fits. It never sends a turn that could pass the run budget of USD 0.25.

Repository variable `GLASSBAY_30_DAY_USD` sets a 30-day limit. The default is 10. Zero suspends the job. Each workflow attempt since UTC midnight 30 days ago reserves the run budget, including failed runs. Missing run history, truncation or API failure stops the job. Counts overstate spend. Set a credit limit on the OpenRouter key as the account-side ceiling.
