# Results

## Day 3: no KV cache, CPU, FP32, batch 1, greedy (with warm-up)

| Prompt                   | Prompt tokens | Generated | TTFT (ms) | TPOT (ms) | Decode tok/s |
|--------------------------|--------------:|----------:|----------:|----------:|-------------:|
| capital of India is?     |            17 |        11 |       201 |       238 |         4.20 |
| who are you?             |            16 |        29 |       195 |       271 |         3.68 |
| India is?                |            15 |        63 |       193 |       353 |         2.84 |
| what is GPU?             |            16 |        64 |       216 |       376 |         2.66 |
| write code for addition… |            23 |        64 |       217 |       398 |         2.51 |

Observation: without a KV cache, every step reprocesses the whole sequence, so TPOT
grows with sequence length (roughly 130 ms fixed + 5 ms per token in the sequence).

## Day 4: KV cache (CPU, FP32, batch 1, greedy, with warm-up, same session)

| Prompt       | Mode               | Prompt tokens | Generated | TTFT (ms) | TPOT (ms) | Decode tok/s |
|--------------|--------------------|--------------:|----------:|----------:|----------:|-------------:|
| what is GPU? | no cache           |            16 |        64 |       131 |       224 |         4.45 |
| what is GPU? | KV cache (18.4 MB) |            16 |        64 |       135 |        90 |        11.08 |

Same output text in both modes. TTFT unchanged (prefill still runs once); TPOT 2.5x lower.
Fit from the no-cache run: ~85 ms fixed per step + ~2.9 ms per token processed. With the
cache a decode step processes 1 token, predicting ~88 ms; measured 90 ms. The remaining
~85 ms is mostly reading ~2.4 GB of FP32 weights per step (~28 GB/s): decode is now
memory-bound, so the next win is batching (several requests share one weight read).