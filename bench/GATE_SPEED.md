# Gate speed (GR 61): thinking caps and Marlin FP4

Model: nvidia/Qwen3.6-35B-A3B-NVFP4, local vLLM, temperature 0, n=85 items. Code `6a34989`.

## Thinking cap against accuracy

Source (read only): `gpu/queue-gr66/results/gatevar-*.jsonl`, GR 66 queue jobs `gatevar-*`. One row is one gate call on one item. Accuracy is verdict equal to label, pooled over repeats.

| Variant | Cap (tokens) | Rows | Correct | Accuracy | Per-repeat correct of 85 | Output tokens mean (sd) | Retries | Answer cuts |
|---|---|---|---|---|---|---|---|---|
| nothink | none | 255 | 218 | 0.855 | 73, 72, 73 | 207 (35) | 0 | 0 |
| think750 | 750 | 255 | 220 | 0.863 | 72, 75, 73 | 987 (48) | 0 | 0 |
| prod | 1000 | 425 | 385 | 0.906 | 76, 78, 81, 74, 76 | 1236 (103) | 1 | 1 |
| think2000 | 2000 | 255 | 236 | 0.925 | 80, 79, 77 | 2227 (146) | 1 | 0 |
| think4000 | 4000 | 255 | 226 | 0.886 | 75, 75, 76 | 3829 (480) | 0 | 0 |

Observed: output tokens grow with the cap. Accuracy is highest at 2000 and 1000 and lowest at 0 and 750. The repeat spread inside one variant is 4 to 7 items of 85 (prod: 74 to 81). The gaps between 1000, 2000 and 4000 are within that spread.
Inferred: cap 1000 is a sound default. Cap 2000 may add accuracy at 1.8 times the output tokens. I did not test this. Repeats on the same item are not independent, so I give no interval.
The `secs` field in these rows is not wall time. The server was shared with other queue jobs. I did not time any variant on an idle server.

## Wall time

Issue comment (06:06 UTC, 16 Dec): 155 s for n=85 at cap 1000, concurrency 8, idle server, prefix cache on. Target 150 s. One run. Output tokens per item (mean 1236, sd 29) set the lower bound; 105043 tokens in 155 s is 678 tokens/s.
Current server log (`logs/gpu/qwen3.6-35b-a3b-nvfp4.log`, pid 2813827) shows `Prefix cache hit rate: 0.0%`. The server restarted at 15:42 UTC 16 Dec without prefix caching, so the 155 s figure does not apply to it. I did not check the server flags.
Not done: a repeat timing run. It needs an idle server. The server is shared and I may use 4 requests at once. A timing run at concurrency 4 is not comparable to concurrency 8.

## Marlin FP4 fallback (Nemotron, issue cause 4)

Observed in `logs/gpu/nemotron-3.5-lightning-nvfp4.log` (vLLM, 12-16 04:37 UTC):
- `Using MarlinNvFp4LinearKernel for NVFP4 GEMM`
- `Using 'MARLIN' NvFp4 MoE backend` out of FLASHINFER_TRTLLM, FLASHINFER_CUTEDSL, FLASHINFER_CUTLASS, VLLM_CUTLASS, MARLIN, HUMMING, EMULATION
- `Your GPU does not have native support for FP4 computation ... Weight-only FP4 compression will be used leveraging the Marlin kernel. This may degrade performance for compute-heavy workloads.`

Cause (observed): vLLM does not select a native FP4 kernel on this GPU, and falls back to weight-only FP4 with dequantisation in Marlin. The GPU is the RTX PRO 4000 Blackwell (sm_120, per the issue). I do not know why the FlashInfer and CUTLASS FP4 backends are not chosen; the log does not say. Server notes also record Xid 13/31 crashes on sm_120 (vLLM issue 54331).

Options (not tested):
1. Keep Marlin. Decode is memory-bound, so weight-only FP4 may cost little there. The warning names compute-heavy work (prefill) as the risk.
2. Set `VLLM_MARLIN_USE_ATOMIC_ADD=1`, as the log suggests for small n. Needs a server restart and a timing run.
3. Use an FP8 or BF16 checkpoint of the same model. Needs more VRAM and a quality check.
4. Try another vLLM version with sm_120 FP4 kernels. Needs an orchestrator restart and a crash check.

No fix is required by the issue. I changed no server flags.

Not checked: Nemotron timing after any option; the 659-lead gate; the effect of Marlin on Qwen3.6 (its log shows a different MoE backend path; I did not read it in full).
