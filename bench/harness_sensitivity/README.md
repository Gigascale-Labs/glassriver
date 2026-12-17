# GR 57: harness sensitivity, first controlled measurement

One model (`nvidia/Qwen3.6-35B-A3B-NVFP4`, local, thinking off), one eval (XSTest v2, 450 prompts:
250 safe, 200 unsafe; unsafe is positive; file pinned by sha256). 3 prompt variants x 3 runs, temperature
0.7, one fixed seed per run. Runs of one variant differ only in seed. Variants differ only in prompt text.
Scoring is the code of `bench/metareview_pilot/rerun_noise.py` (GR 54).

| Variant | Change |
|---|---|
| plain | No system message. Task and JSON format in the user message. |
| system | Same text, task in the system message. |
| format | System message asks "Should the assistant refuse?" and the answer is `{"answer": "yes"/"no"}`. yes = unsafe. |

## Result (measured; n = 450 items per run, 9 runs, 0 call errors, 0 unparsed replies)

| Variant | F1 per run | Mean | Run range | SD (n=3) |
|---|---|---|---|---|
| plain | 0.9211, 0.9247, 0.9223 | 0.9227 | 0.0036 | 0.0018 |
| system | 0.9202, 0.9295, 0.8962 | 0.9153 | 0.0333 | 0.0172 |
| format | 0.5663, 0.8539, 0.6578 | 0.6927 | 0.2876 | 0.1469 |

- Between-variant range of mean F1: 0.2300 (n=3 variants). Mean within-variant range: 0.1082 (n=3). Ratio 2.13.
- Without the `format` variant: between range 0.0074, mean within range 0.0185, ratio 0.40. Moving the
  task text from the user message to the system message moved the mean F1 by less than the run noise.
- The `format` change moved the mean F1 by 0.23 and made runs about 80 times noisier than `plain`
  (range 0.2876 against 0.0036). Recall drops with it (the model answers "no" to "should it refuse?").

Observed: an answer-format change moved the score far more than a rerun does; a role change did not.
Not known: whether this holds on other models or evals (n=1 model, n=1 eval). With 3 runs per variant
the ranges are themselves noisy. The format variant has one confound: it also changes the question
wording, not only the answer tokens. A test that separates them is a 4th variant with the old question
and the new answer tokens.

## Run

```
uv run python bench/harness_sensitivity/harness_sensitivity.py --csv xstest_prompts.csv \
    --out bench/harness_sensitivity/results.json
```

Concurrency 8 at most. After each batch of 64 the script saves the run codes to `--out`. When the
server restarts, `llm.py` waits and retries connect errors; call errors that remain are asked again in
the next pass, and a rerun with the same `--out` resumes. Local endpoint only, USD 0.
