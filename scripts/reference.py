"""Hugging Face reference outputs (FP32) that tests/test_qwen3.py compares the engine against."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from engine.config import ROOT, load_settings

# used only by this script (engine-wide settings live in config.env)
REFERENCE_DTYPE = torch.float32    # always FP32, whatever MINI_ENGINE_DTYPE says: the tests compare against it
NEW_TOKENS = 32                    # greedy tokens generated per case
RANDOM_PROMPT_LEN = 64             # length of the random-token case
OUTPUT_FILE = ROOT / "reference" / "reference_fp32.pt"

MODEL = str(load_settings().model_dir)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=REFERENCE_DTYPE).eval()

def chat_ids(msg):
    text = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok(text, return_tensors="pt").input_ids

def random_ids(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, tok.vocab_size, (1, n), generator=g)

def attach_hooks(store):
    m = model.model
    def save(name):
        def fn(mod, args, kwargs, out):
            x = args[0] if args else kwargs["hidden_states"]
            y = out[0] if isinstance(out, tuple) else out
            store[name + ".in"] = x.detach().clone()
            store[name + ".out"] = y.detach().clone()
        return fn
    def save_rope(mod, args, kwargs, out):
        store["rope_cos"]= out[0].detach().clone()
        store["rope_sin"]= out[1].detach().clone()
    hooks = [m.embed_tokens.register_forward_hook(save("embed"), with_kwargs=True),
             m.layers[0].input_layernorm.register_forward_hook(save("layer0.input_layernorm"), with_kwargs=True),
             m.norm.register_forward_hook(save("final_norm"), with_kwargs=True)]
    for i, layer in enumerate(m.layers):
        hooks.append(layer.register_forward_hook(save(f"layer{i}"), with_kwargs=True))
    hooks.append(m.rotary_emb.register_forward_hook(save_rope, with_kwargs=True))
    hooks.append(m.layers[0].self_attn.register_forward_hook(save("layer0.self_attn"), with_kwargs=True))
    hooks.append(m.layers[0].mlp.register_forward_hook(save("layer0.mlp"), with_kwargs=True))
    return hooks

@torch.no_grad()
def reference_for(name, ids):
    store = {}
    hooks = attach_hooks(store)
    logits = model(ids).logits
    for h in hooks:
        h.remove()
    gen = model.generate(ids, attention_mask=torch.ones_like(ids),
                         max_new_tokens=NEW_TOKENS, do_sample=False)
    return {"name": name, "input_ids": ids, "logits": logits, "acts": store, "greedy_ids": gen}

if __name__ == "__main__":
    cases = [("france", chat_ids("What is the capital of France?")),
             ("gpus", chat_ids("Write one sentence about GPUs.")),
             ("count", chat_ids("1, 2, 3, 4,")),
             (f"random{RANDOM_PROMPT_LEN}", random_ids(RANDOM_PROMPT_LEN))]
    refs = [reference_for(n, ids) for n, ids in cases]
    OUTPUT_FILE.parent.mkdir(exist_ok=True)
    torch.save(refs, OUTPUT_FILE)
    for r in refs:
        print(r["name"], tuple(r["input_ids"].shape), tuple(r["logits"].shape), len(r["acts"]), "recordings")