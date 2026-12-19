# Results

## Day 3: no KV cache, CPU, FP32, batch 1, greedy (with warm-up)

| Prompt | Prompt tokens | Generated | TTFT (ms) | TPOT (ms) | Decode tok/s |
|---|---|---|---|---|---|
| capital of India is? | 17 | 11 | 201 | 238 | 4.20 |
| who are you? | 16 | 29 | 195 | 271 | 3.68 |
| India is? | 15 | 63 | 193 | 353 | 2.84 |
| what is GPU? | 16 | 64 | 216 | 376 | 2.66 |
| write code for addition… | 23 | 64 | 217 | 398 | 2.51 |

Observation: without a KV cache, every step reprocesses the whole sequence, so TPOT
grows with sequence length (roughly 130 ms fixed + 5 ms per token in the sequence).