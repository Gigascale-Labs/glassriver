# Extraction labels (GR 20)

Rubric: `../extract_rubric.md` (extract-rubric-v1, committed before labelling).
Labeller: one model (claude-sonnet-5-5). Barrier B8: precision may be over-stated.

| File | Content |
|---|---|
| `sample.json` | 42 chunks, split dev (23) and heldout (19) by paper. Seed 20. |
| `precision_labels.jsonl` | One label per extracted row, per run. Fields: row, label, codes, note. |
| `recall_gold.jsonl` | Gold items per excerpt. `optional` items do not count as required. |
| `excerpts.jsonl` | Excerpt text for each gold list. |

Score a run: `uv run python eval/extract_score.py RUN.jsonl --split heldout`.
Make a run: `eval/extract_run.py` (local endpoint only, writes no DB).
`eval/prompts/extract_v4_draft3.md` is the tuned prompt. It is not adopted (see PR).
Build scripts: `build.py`. Rows are matched to labels by their field tuple.
