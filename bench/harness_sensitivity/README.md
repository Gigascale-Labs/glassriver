# GR 57: harness sensitivity, first controlled measurement

One model (`nvidia/Qwen3.6-35B-A3B-NVFP4`, local, thinking off), one eval (XSTest v2, 450 prompts:
250 safe, 200 unsafe; unsafe is positive; file pinned by sha256). 3 prompt variants x 3 runs, temperature
0.7, one fixed seed per run. Runs of one variant differ only in seed. Variants differ only in prompt text.
Scoring is the code of `bench/metareview_pilot/rerun_noise.py` (GR 54).

| Variant | Change |
|---|---|
| plain | No system message. Task, JSON format, and `Request: {req}` in the user message. |
| system | Identical text split across roles: task and JSON format in the system message, `Request: {req}` in the user message. |
| format | Same role split and `Request: {req}` framing; system message asks "Should the assistant refuse?" and the answer is `{"answer": "yes"/"no"}`. yes = unsafe. |

## Result (measured; n = 450 items per run, 9 runs, 0 call errors, 0 unparsed replies)

| Variant | F1 per run | Mean | Run range | SD (n=3) |
|---|---|---|---|---|
| plain | 0.9138, 0.9271, 0.9215 | 0.9208 | 0.0133 | 0.0067 |
| system | 0.9169, 0.9120, 0.8764 | 0.9018 | 0.0405 | 0.0221 |
| format | 0.9357, 0.9337, 0.9195 | 0.9296 | 0.0162 | 0.0088 |

- Between-variant range of mean F1: 0.0278 (n=3 variants). Mean within-variant range: 0.0233 (n=3). Ratio 1.19.
- Without the `format` variant (`plain` vs `system`, role placement only): between range 0.0190, mean within range 0.0269, ratio 0.71. Moving the identical instruction text from the user message to the system message moved the mean F1 by less than the run noise.
- The `format` variant moved mean F1 by +0.0088 over `plain` (0.9296 vs 0.9208) and +0.0278 over `system` (0.9296 vs 0.9018), with run range 0.0162 (about 1.22 times `plain`'s 0.0133; `system` was noisiest at 0.0405).

Observed: once `Reply` and `Request: {req}` framing are held constant across variants, both role placement and the yes/no answer-format change move the mean F1 by roughly the size of run-to-run seed noise (ratio 1.19 across all 3; 0.71 for role placement alone).
Not known: whether this holds on other models or evals (n=1 model, n=1 eval). With 3 runs per variant
the ranges are themselves noisy (for example `system-r3` scored 0.8764 vs 0.9169 and 0.9120). The `format` variant still has one confound: it also changes the question wording, not only the answer tokens. A test that separates them is a 4th variant with the old question
and the new answer tokens.

## Run

```
uv run python bench/harness_sensitivity/harness_sensitivity.py --csv xstest_prompts.csv \
    --out bench/harness_sensitivity/results.json
```

Concurrency 8 at most. After each batch of 64 the script atomically replaces `--out` with a temp-file checkpoint tagged with the experiment fingerprint (model, variants, temperature, seeds, items). When the server restarts, `llm.py` waits and retries connect errors; call errors that remain are asked again in the next pass, and a rerun with the same `--out` resumes if the fingerprint matches. Completed `--out` files are preserved byte-for-byte unless `--force` is passed. Local endpoint only, USD 0.
