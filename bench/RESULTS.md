# opencode vs llm.py, local endpoint

Answer: do not switch. opencode 1.19.6 enforces a schema, but it adds 56% time on gate and loses most rows on extract.

Setup (measured): Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 at 127.0.0.1:8301, concurrency 1, 2 reps.
Gate: 10 items (5 gate=yes, 5 gate=no). Extract: 10 chunks (random, seed 1). n = 20 calls per stage per harness.
Script: `bench/bench_opencode.py`. Raw: `bench/results.json`. Inputs: `bench/inputs.json`.

| Metric | Gate llm.py | Gate opencode | Extract llm.py | Extract opencode |
|---|---|---|---|---|
| Valid JSON, schema-checked | 20/20 | 20/20 | 20/20 | 20/20 |
| Time per call, mean (sd) | 0.28 s (0.03) | 0.43 s (0.05) | 7.60 s (8.87) | 2.50 s (5.44) |
| Input tokens, mean (sd) | 1380 (74) | 2007 (74) | 2397 (237) | 3211 (237) |
| Output tokens, mean (sd) | 42 (3) | 54 (4) | 1243 (1451) | 375 (859) |

Agreement (measured):
- Gate: verdict 20/20 equal. Fields (subject, area, numbers) 18/20 equal. The 2 differences are one item, `numbers` false vs true.
- Gate paired time ratio opencode/llm.py: 1.56 (sd 0.10, n=20). Absolute gap 0.16 s.
- Extract: 200 rows from llm.py, 64 from opencode (n=20 calls). Of 9 calls where llm.py returned 10 or more rows, opencode returned fewer in 7 (0 rows in 5 of them, 3 distinct chunks across both reps).
- Extract value recall of opencode against llm.py: mean 0.26 (sd 0.43, n=13 calls with llm.py rows).
- The lower extract time is an artefact: opencode returns early with few or no rows.

How opencode enforces the schema (observed in the 1.19.6 binary and API): it adds a `StructuredOutput` tool and validates the tool call. It does not use vLLM guided decoding. The model must choose to call the tool. On long outputs, Qwen3-30B-A3B returns an empty or short array.

Input overhead (measured): about +630 input tokens per call, from the opencode system prompt and tool list, with all tools disabled.

Not checked: opencode sampling temperature (llm.py uses 0; I did not set or read opencode's value, and this may explain the wrong-model and wrong-eval names in extract); other models; concurrency above 1; opencode `--format json` run mode; the effect of a longer agent prompt. A test that would settle the temperature question: set `temperature: 0` in the model options in the generated config and rerun.

Decision rule from PLAN B3: over 50% added time means do not switch. Gate adds 56%. Extract loses rows. Keep llm.py. The adapter stays off (`harness: llm` in config.yaml).
