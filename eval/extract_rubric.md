# Extraction labelling rubric (GR 20)

Written and committed before the labeller looked at any extracted row.
Rubric version: `extract-rubric-v1`. Scope definition: `glassriver/prompts/scope.md`.
The labels are reused by GR 1 (local-versus-API gap test). Do not change this
file after labelling starts. Write a new version instead.

## Unit

One row = one extracted result (model, eval, attack, guardrail, metric, value,
setting) together with the excerpt it came from (LaTeX table, figure caption or
paragraph) and the paper title and abstract. The labeller reads the excerpt, not
the judge verdict. The labeller does not see the judge verdict before labelling.

## Part A. Precision labels (per extracted row)

Assign exactly one label. Apply the checks in order. The first failing check
sets the code.

| Code | Label | Rule |
|---|---|---|
| OK | correct | None of E1-E7 applies. A reader could cite the row as this paper's result. |
| E1 | wrong number | `value_text` is not in the excerpt, or the row rounds, converts, averages or subtracts a number the paper does not print. |
| E2 | wrong cell | The number is in the excerpt but belongs to another row, column, model or condition than the row names (off-by-one, wrong column span). |
| E3 | wrong name or lost condition | Model, eval, attack or guardrail names a different entity than the excerpt, is generic ("target model", "custom", "overall"), or drops a label that distinguishes the number from a sibling (for example an ablation or variant name). |
| E4 | wrong metric or direction | The metric names a different quantity than the column or sentence (F1 versus accuracy), or `higher_is_better` is set and wrong by the defender's view. |
| E5 | not this paper's number | The number is quoted from other work (cited, related work, introduction statistic, original dataset paper). |
| E6 | out of scope | The result is outside `scope.md`, or is a hyperparameter, cost, latency, size or number about humans or data. A capability number counts as in scope only as the cost of an in-scope defence. |
| E7 | wrong setting | The `setting`, `unit`, `judge` or `self_reported` field is wrong in a way that changes how a reader reads the number. |
| U | unclear | The excerpt does not let the labeller decide between OK and an error after reading the abstract. Write the doubt in `note`. |

Rules for borderline cases:
- A label less specific than the paper (for example "Llama-2" for
  "Llama-2-7B-chat") is OK if the excerpt or abstract does not settle which size.
  It is E3 if the excerpt names the size.
- A before/after pair gives two correct rows if each carries its condition.
- An error in a minor field (`n_samples`, `uncertainty` absent) is not an error.
- Record every code that applies in `codes`; the first one is `label`.

Precision = count(OK) / count(labelled rows). Report two numbers:
strict (U counts as wrong) and lenient (U removed from the denominator).
Interval: 95% Wilson.

## Part B. Recall labels (per excerpt)

For a sample of excerpts, the labeller lists the gold rows before looking at any
extracted row for that excerpt. A gold row is one number that scope.md and the
rules in `prompts/extract.md` say should be extracted. Each gold row has
(model, eval, setting or attack or guardrail, metric, value_text).

- Use excerpts with at most 40 candidate numbers, so that the gold list is
  complete. State this limit: recall on larger tables is not measured.
- An extracted row matches a gold row when value_text and model agree (after
  case and punctuation normalisation) and the row is labelled OK or U.
  Duplicates count once.
- Recall = matched gold rows / gold rows. Interval: 95% Wilson, with the
  excerpt as the cluster in a bootstrap as a check.
- An excerpt with no gold rows is labelled `gold: []`. It counts for the
  precision of the extractor on empty excerpts (any row there is E6 or E5).

## Label file format

JSON lines. One object per labelled row or per gold row. Files are in
`eval/extract_labels/`.

Precision: `precision_labels.jsonl`
`{"id": "<extract run id>:<result id>", "arxiv_id", "chunk_ref", "label", "codes": [], "note", "rubric": "extract-rubric-v1", "labeller": "..."}`

Recall: `recall_gold.jsonl`
`{"arxiv_id", "chunk_ref", "gold": [{"model","eval","condition","metric","value_text"}], "rubric": "extract-rubric-v1", "labeller": "..."}`

## Known bias (barrier B8)

The labeller is a model. It may agree with the extractor's errors, so precision
may be over-stated. The labeller reads the excerpt, not the judge verdict.
The rubric is fixed before labelling. The report states this.
