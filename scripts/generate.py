import sys, time, torch
from transformers import AutoTokenizer
from engine.qwen3 import MODEL_DIR, load_config, load_weights, load_eos_ids, forward, greedy_stream

def main():
    question = " ".join(sys.argv[1:]) or "What is the capital of France?"
    cfg, weights = load_config(), load_weights()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))       # text <-> IDs only, no model code

    messages = [{"role": "user", "content": question}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    input_ids = torch.tensor([tok.encode(text)])               # [1, T]

    with torch.inference_mode():
        forward(input_ids, weights, cfg, logits_to_keep=1)     # warm-up: pay start-up cost, discard

    token_times, new_ids = [], []
    start = time.perf_counter()
    for token_id in greedy_stream(input_ids, weights, cfg, max_new_tokens=64, eos_ids=load_eos_ids()):
        token_times.append(time.perf_counter())
        new_ids.append(token_id)
        print(tok.decode([token_id], skip_special_tokens=True), end="", flush=True)   # live
    print()

    n = len(new_ids)
    ttft = token_times[0] - start
    print(f"prompt {input_ids.shape[1]} tokens, generated {n} tokens")
    print(f"TTFT {ttft * 1000:.0f} ms")
    if n > 1:
        tpot = (token_times[-1] - token_times[0]) / (n - 1)
        print(f"TPOT {tpot * 1000:.0f} ms  ->  decode speed {1 / tpot:.2f} tokens/s")

if __name__ == "__main__":
    main()