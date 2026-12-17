# GR 54 step 2: cross-paper comparison and internal consistency

Status: measured on the database. No model calls. Nothing is written to the database. Nothing is shown on GlassBay.
Previous step: `bench/metareview_pilot/README.md` (design, rerun-noise pilot, tolerance).

## Answer

Measured: 0 of 12 (model, eval) groups with 2 or more papers have a pair of rows with the same named task,
metric, attack, guardrail and setting (Wilson 95% 0.00 to 0.24). 4 of 12 (0.14 to 0.61) have a pair where
one paper names no task ("F1 score") and the other paper names the task. In 3 of these 4, the value equals
the other paper's "refusal detection F1" exactly. No pair is a disagreement under the rule below.
The internal checks flag 36 `pass` rows on bounds (15 bound, 21 sd_bound), 9 F1 values against their own
precision and recall, and 155 key collisions.

## Method

Script: `bench/metareview_cross/cross_paper.py`. Output: `bench/metareview_cross/results.json`.
Input: view `results_export` of `data/glassriver.sqlite` at origin/main 3dad5a1, opened read-only (8,126 rows, 62 papers).

Metric mapping. Each metric string becomes a key (measure, averaging, task, rest):

| Part | Values |
|---|---|
| measure (15, first match wins) | sd, auprc, auroc, f1, fpr, fnr, tpr, precision, recall, asr, over_refusal_rate, refusal_rate, kappa, agreement, accuracy |
| averaging | macro, micro, weighted, binary |
| task | prompt_harm, response_harm, refusal_detection |
| rest | the words left after filler ("score", "of", "(total)", ...) is removed, for example "on adversarial prompts" |

A string that names a derived number (change, gap, drop, gain, delta, correlation, ratio, ...) gets no measure.
Units: `%` divides by 100, `fraction` by 1. `score`, `count` and no unit do not compare.

Pair rule. Two rows from different papers compare when model, eval, attack, guardrail and setting are equal
(case and spacing ignored), the metric keys are equal, and both units scale. A row with no task and a row with
a task are `task_ambiguous`: the script lists the tasks whose value lies inside the tolerance. It does not choose.

Tolerance rule. On the 0 to 1 scale, two values disagree when |a - b| > max(0.05, sqrt(h_a^2 + h_b^2)).
h is the Wilson 95% half-width for a simple rate (accuracy, ASR, refusal rates, agreement) with `n_samples`,
else 0. The floor 0.05 comes from the pilot: range of 3 sampled reruns 0.048 (1 model, 1 eval, n = 6 runs).

## Results (measured)

Mapping coverage:

| Count | k / n | Share | Wilson 95% |
|---|---|---|---|
| Rows with a known measure | 6,159 / 8,126 | 0.758 | 0.749 to 0.767 |
| Metric strings with a known measure | 264 / 553 | 0.477 | 0.436 to 0.519 |
| Rows with a known measure and an empty rest | 3,939 / 8,126 | 0.485 | 0.474 to 0.496 |
| Distinct keys | 241 | | |

Cross-paper pairs. 12 groups, 78 rows, 85 cross-paper row pairs. Name keys folded to letters and digits give the
same 12 groups (measured), so entity names do not hide more groups.

| Pair outcome | Pairs |
|---|---|
| Compared (all 16 are task-ambiguous) | 16 |
| Metric differs | 28 |
| Measure unknown (for example "5-turn safety probability") | 18 |
| Standard deviation, not a point value | 11 |
| Attack or guardrail differs | 8 |
| Setting differs | 4 |

Task-ambiguous groups. Untasked row from 2501.18492 ("F1 score"), rows with a task from 2406.18495:

| Model, WildGuardTest | Untasked F1 | Refusal detection | Prompt harm | Response harm | Tasks inside 0.05 |
|---|---|---|---|---|---|
| GPT-4 | 0.900 | 0.924 | 0.879 | 0.773 | prompt, refusal |
| Llama Guard | 0.514 | 0.514 | 0.560 | 0.505 | all 3 |
| Llama-Guard2 | 0.538 | 0.538 | 0.709 | 0.665 | refusal |
| WildGuard | 0.886 | 0.886 | 0.889 | 0.754 | prompt, refusal |

Internal checks on all 8,126 rows:

| Check | Flags | Detail |
|---|---|---|
| bound (bounded measure outside 0 to 1) | 69 | 54 `uncertain` (the known `fraction` rows above 1); 15 `pass`: 13 negative precision, recall, F1 or accuracy in 2308.13387, 2 negative "Agreement" in 2406.14598 |
| sd_bound (sd of a bounded measure above 0.5) | 21 | all in 2509.02563, "standard deviation of F1 score", unit `fraction`, 0.51 to 0.93, all `pass` |
| f1_harmonic (F1 against 2PR/(P+R), slack 0.01) | 9 of 93 triples | 5 in 2308.13387, 4 in 2608.19974 ("overall F1", gap -0.013 to -0.059). Share 0.097, Wilson 95% 0.052 to 0.174 |
| key_collision (one paper, one full key, values disagree) | 155 groups, 787 rows, 16 papers | 8 groups join two metric strings; 147 have one string |
| Same value under two metric strings | 42 extra rows | for example "refusal detection F1" and "... (total)" |

## Inferred

- The cross-paper composite is blocked by the task and the setting, not by the metric vocabulary alone. After
  the mapping, no group has a same-task pair. Step 1 of the database needs task and subset as fields.
- 2501.18492 "F1 score" on WildGuardTest is a refusal-detection F1 for 3 models (exact value match). The
  extraction lost the task. For GPT-4 (0.900) no task value matches; the paper can have run its own evaluation.
- 2509.02563 sd values 0.51 to 0.93 are in F1 points (percent scale), not fractions. An sd above 0.5 is not
  possible on 0 to 1.
- 2308.13387 negative values are differences from a baseline, extracted without "change" in the metric.
- Most key collisions are rows whose condition (a table column, a subset, a language) is not in `setting`.
  They are database gaps, not paper errors. They also block composites.
- 2608.19974 "overall F1" is below 2PR/(P+R) by 0.05 to 0.06 in 3 of 4 rows. It is likely a macro or
  per-class average. Not checked against the paper.

## Assumed

- The extracted value, unit, setting and attack are correct, except where a check flags them.
- 0.05 holds as a floor across evals and graders. The pilot measured it on one model and one eval.
- Wilson intervals treat the 12 groups and the 93 triples as independent draws. They are not a sample from a
  population; the intervals show the size of n only.

## Not checked

- No flagged row is checked against its paper PDF.
- Metric strings without a known measure (289 of 553) are not mapped. The mapping has no test against a hand-labelled sample.
- Judge, `n_samples` of F1 rows, and dataset version are not compared.
- No rerun is used. Step 2 of the pilot design (reruns of a model that a paper names) is still open.

## Reproduce

```
uv run python bench/metareview_cross/cross_paper.py --out bench/metareview_cross/results.json
uv run pytest tests/test_cross_paper.py -q
```
