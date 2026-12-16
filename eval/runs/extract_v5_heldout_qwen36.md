# extract-v5 run files (GR 20)

The current labels cannot score extract-v5. The numbers below are not comparable with the v4 or baseline numbers.

## Files

| File | Content |
|---|---|
| `extract_v5_heldout_qwen36.jsonl` | Run output: 31 chunks, 183 rows. It holds 15 heldout and 16 dev chunks, not only heldout. |
| `extract_v5_heldout_unlabelled.jsonl` | 70 heldout rows that match no label. |

## Setup

| Item | v5 (these files) | Baseline and v4 (PR #39) |
|---|---|---|
| Model | `nvidia/Qwen3.6-35B-A3B-NVFP4` | `Qwen3-30B-A3B-Instruct-2507-FP8` |
| Prompt | extract-v5 | extract-v3 (baseline), v4 draft3 |
| Chunks | re-chunked with the PR #44 parser | chunks from before PR #44 |

The model, the prompt and the chunks all differ.

## Scores against the current labels

| Split | Precision (strict) | Recall | Recall on run chunks only |
|---|---|---|---|
| heldout | 6/9, n = 1 chunk | 6/33, n = 1 chunk | 6/28, n = 1 chunk with hits |
| all | 6/9, n = 1 chunk | 6/61, n = 1 chunk | 6/46, n = 1 chunk with hits |

None of these is the precision or recall of v5.

1. All 9 labelled rows (6 OK, 3 U) and all 6 recall hits come from 1 chunk: `2610.11773`, `Table 2`. Recall counts a hit only on a labelled row. So n = 1 chunk for both numbers. The Wilson intervals that `extract_score.py` prints treat rows as independent. They do not apply.
2. The recall denominator includes gold from chunks that did not run. `extract_score.py` counts these items as misses.

| Split | Chunks not run | Required gold items in them |
|---|---|---|
| heldout | 4 of 19 | 5 of 33 |
| all | 11 of 42 | 15 of 61 |

3. The model changes together with the prompt and the chunks.

## Chunks not run

The 11 refs do not exist in the re-chunked set. An 80-character text probe finds 7 of them under other paragraph numbers.

| Paper | Split | Old ref | New ref |
|---|---|---|---|
| 2608.19729 | dev | paragraph 117 | paragraph 122 |
| 2608.19812 | heldout | paragraph 29 | paragraph 28 |
| 2608.19812 | heldout | paragraph 34 | paragraph 33 |
| 2610.09600 | dev | paragraph 50 | paragraph 51 |
| 2610.09600 | dev | paragraph 75 | paragraph 77 |
| 2610.11773 | heldout | paragraph 125 | paragraph 124 |
| 2612.11370 | heldout | paragraph 138 | paragraph 139 |

Not found by the probe (all dev): `2608.20756` paragraph 47, and `2608.21230` paragraphs 87, 94 and 112.
