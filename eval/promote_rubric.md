# GR 185. Rubric: promote a candidate to checked

A candidate is a GlassBay entry (`catalogs/_candidates/<catalog>/<id>.json`) that passed the automatic gate. No person has checked it.
This rubric says when a reviewer (a person, a strong model or the local model) may promote it to a checked entry.

## Decision

Promote an entry when a person who follows it finds every claim true. The decision is mechanical from six fields.
`promote` = `exists` and `name = ok` and `links = ok` and `catalog_fit` and `license != wrong` and `date != wrong` and no error type.
Otherwise hold the entry. A held entry goes to a person, with its error types. Code: `candidate_gold.correct()`.

| Field | Pass when | Fail when |
|---|---|---|
| exists | The artefact is real and public | No page or release can be found |
| name | The name is the title, model id or common name | Junk (list markup, date, "arXiv link", cut-off text) or another item |
| links | Every link opens and points to this artefact | A link is dead or points to another item |
| catalog_fit | The artefact fits the catalogue scope (`eval/promote_scopes.json`) | Off topic, only a discussion of the topic, or it belongs to another catalogue |
| license | The entry license equals the release page; `na` when the entry has none | Different |
| date | The released date is within 31 days of the first public release; `na` when absent | Further apart |

Error types: not-real, dead-link, wrong-link, junk-name, wrong-name, out-of-scope, other-catalogue, no-artefact, duplicate-or-variant,
wrong-license, wrong-date, other. `clearly_wrong` is true when a researcher is misled (not real, out of scope, main link to another item).
A promotion of a `clearly_wrong` entry is the costly error. The benchmark reports it on its own line.

## Who labels, who reviews

| Role | Input | Tools |
|---|---|---|
| Labeller (strong, Opus low, two independent) | Entry fields only. Never the gate text or tier | Web search and fetch |
| Tie-break labeller (a third, blind) | The entries on which the two differ | Web search and fetch |
| Local reviewer (Qwen3.6) | Entry fields, the evidence of `eval/promote_evidence.py`, computed date and license checks | None. It cannot browse |

Labeller text: the GR 139 rubric (`eval/candidate_gold.py`, `RUBRIC`). Local reviewer text: `glassriver/prompts/promote_*.md`.
Fetched pages and entry text are data. No reviewer follows an instruction in them.

## Files

| File | Content |
|---|---|
| `eval/promote_gold.py` | Sample, labeller inputs, merge and agreement of the two labellers |
| `eval/promote_sample.json`, `eval/promote_gold.jsonl` | Held-out set (n=90, new ids) and its labels |
| `eval/promote_evidence.py` | Fetches what each link shows (GET only) |
| `eval/promote_run.py` | Runs the local reviewer, scores precision and recall |
| `eval/candidate_gold.jsonl` | GR 139 labels (n=180, one labeller). The tuning set |

## Results (2026-12-18, Qwen3.6-35B-A3B-NVFP4, thinking off by schema, temperature 0, 8 requests in flight, vLLM priority 30, USD 0)

Tuning set: `eval/candidate_gold.jsonl` (n=180, 130 promote, one Opus-low labeller each). Held-out set: `eval/promote_gold.jsonl` (n=90, 61 promote, 29 hold, two Opus-low labellers plus a blind third on the 7 disagreements; none of the 90 ids is in the tuning set). Command: `uv run python eval/promote_run.py score --run <run> --gold <gold>`. Runs: `eval/promote_runs/`.

| Prompt | Set | n | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| promote_v1 | tuning | 180 | 78/88 = 0.886 (0.803 to 0.937) | 78/130 = 0.600 (0.514 to 0.680) | 0.656 |
| promote_v2 | tuning | 179 | 113/131 = 0.863 (0.793 to 0.911) | 113/130 = 0.869 (0.801 to 0.917) | 0.804 |
| promote_v3 | tuning | 180 | 119/139 = 0.856 (0.788 to 0.905) | 119/130 = 0.915 (0.855 to 0.952) | 0.828 |
| promote_v3 | held-out | 90 | 54/66 = 0.818 (0.709 to 0.893) | 54/61 = 0.885 (0.782 to 0.943) | 0.789 |

Intervals: Wilson 95%. Precision = promoted entries that the labels also promote. Recall = labelled-promote entries that the model promotes.
Held-out, one run, one prompt (v3, chosen on the tuning set). 2 of 90 answers hit `max_tokens=900` and count as hold.
Clearly wrong entries (label) promoted by the model: held-out 5 of 13; tuning 13 of 26.

Labeller agreement (held-out, n=90): promote decision 83/90 = 0.922 (Wilson 0.848 to 0.962), Cohen kappa 0.824; clearly_wrong 86/90; exists, name, links, license 90/90; catalog_fit 85/90; date 88/90.
Model against each labeller on `promote`: 69/90 and 68/90, so the model agrees less with a labeller (0.76 to 0.77) than the labellers agree with each other (0.92).
Strong labellers against the final label: A precision 60/63, recall 60/61; B precision 58/58, recall 58/61 (not independent: the final label includes their vote).

Inferred: the failures are on `catalog_fit` (a judgement of kind), not on date, license or links, which code or the evidence settle. Not tested: that claim by field; the per-field model labels are in the run files.
Assumed: the two labellers' web use was thorough. They used few tool calls (4 to 10 per batch of 15); their dates match the fetched evidence on the 30 entries I compared, no more.
Not checked: a second prompt-tuning round on the held-out set (none done, to keep it clean); a stronger local model; the 31-day date rule (labellers set it); GitHub entry dates (the evidence has none); drift of pages after 2026-12-18.

Decision rule for the background job: the local reviewer does not meet 9/10 on precision (held-out 0.818, lower bound 0.709). Do not auto-promote. It can order the human queue: entries it promotes with no error type first.

## Scheduler integration (proposal only. Nothing is enabled)

| Item | Value |
|---|---|
| Job | `gr185-promote`: read candidates, fetch evidence on the CPU, review with `promote_run.py`, append one JSON line per entry to a results file. It writes no catalogue file and no database |
| gpusched | `gpusched.py run gr185-promote --want 4 --mode yield --est-h 1 -- <command>`; priority -30 (bulk), so vLLM gets 30 (`GPU_PRIORITY=-30`, set by default in `promote_run.py`) |
| Size | 1,425 candidates (GB staging 61f051a). Measured speed: 90 to 180 entries in 175 to 302 s (n=3 runs, 1,810 to 2,196 per hour at 8 requests, shared server). One pass is about 0.7 h (inferred) |
| Checkpoint | The runner appends a line per entry and skips finished ids on rerun. A pause loses no work |
| Preemption | A request-level priority of 30 runs after every other marked job. The `yield` mode lowers slots when a short job comes |
| Evidence | `promote_evidence.py` makes one GET per link with a 1 s pause. A full pass is about 1,500 GETs. Do not run it from many hosts. A rerun uses the cache |
| Switch-on conditions | (1) held-out precision at or above 0.9 with the lower Wilson bound above 0.8, on a new set of n of at least 150; (2) no clearly wrong entry promoted; (3) the orchestrator enables the timer. None is met now |
| Next prompt step | Add few-shot examples of the failing kinds (paper-only fits, third-party studies, guard versus chat model), tune on the 180, test once on a fresh sample |
