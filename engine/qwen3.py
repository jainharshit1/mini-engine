import json
import torch
from pathlib import Path
from safetensors.torch import load_file
import math
import torch.nn.functional as F

# the project folder (D:\mini-engine)
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "Qwen3-0.6B"                     # the weights inside it


def load_config(model_dir=MODEL_DIR):
    return json.loads((Path(model_dir) / "config.json").read_text())


def load_weights(model_dir=MODEL_DIR, dtype=torch.float32):
    weights = load_file(str(Path(model_dir) / "model.safetensors"))
    return {weight_name: weight_tensor.to(dtype) for weight_name, weight_tensor in weights.items()}


def rms_norm(x, weight, eps):
    """x: [..., d], weight: [d] -> same shape as x."""
    dtype = x.dtype
    x = x.float()
    ms = x.pow(2).mean(dim=-1, keepdim=True)
    x = x * torch.rsqrt(ms + eps)
    return weight * x.to(dtype)


def embed(ids, weights):
    """ids: [B, T] token numbers -> [B, T, hidden_size] vectors."""
    return weights["model.embed_tokens.weight"][ids]


def rope_cos_sin(positions, head_dim, base, dtype=torch.float32):
    """positions: [T] whole numbers -> cos, sin: [T, head_dim]."""
    speed = 1.0 / (base ** (torch.arange(0, head_dim,
                   2).float() / head_dim))   # [head_dim/2]
    # [T, head_dim/2]
    angle = positions.float()[:, None] * speed[None, :]
    # [T, head_dim]
    angle = torch.cat([angle, angle], dim=-1)
    return angle.cos().to(dtype), angle.sin().to(dtype)


def rotate_half(x):
    """[..., d] -> [..., d]: first half a, second half b  ->  [-b, a]."""
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    return torch.cat([-second, first], dim=-1)


def apply_rope(x, cos, sin):
    """x: [B, T, heads, head_dim]; cos, sin: [T, head_dim] -> same shape as x."""
    cos, sin = cos[:, None, :], sin[:, None,
                                    # [T, 1, head_dim]: same angles for every head
                                    :]
    return x * cos + rotate_half(x) * sin


def attention(x, weights, layer, cfg, cos, sin):
    """x: [B, T, hidden] (already normalized) -> [B, T, hidden]."""
    B, T, _ = x.shape
    H, KV, D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    G = H // KV                                     # query heads sharing each KV head
    eps = cfg["rms_norm_eps"]
    p = f"model.layers.{layer}.self_attn."

    # 1. projections, cut into heads (tokens-first)
    q = (x @ weights[p + "q_proj.weight"].T).view(B, T, H, D)
    k = (x @ weights[p + "k_proj.weight"].T).view(B, T, KV, D)
    v = (x @ weights[p + "v_proj.weight"].T).view(B, T, KV, D)

    # 2. QK-norm, 3. RoPE
    q = apply_rope(rms_norm(q, weights[p + "q_norm.weight"], eps), cos, sin)
    k = apply_rope(rms_norm(k, weights[p + "k_norm.weight"], eps), cos, sin)

    # 4. GQA without copying K/V: stack each KV head's G query heads as extra rows
    q = q.view(B, T, KV, G, D).permute(0, 2, 3, 1, 4).reshape(
        B, KV, G * T, D)   # [B, KV, G*T, D]
    # [B, KV, T, D]
    k = k.transpose(1, 2)
    # [B, KV, T, D]
    v = v.transpose(1, 2)

    # 5. scores, 6. causal mask (repeated for each group member), 7. softmax
    scores = (q @ k.transpose(-1, -2)) / \
        math.sqrt(D)                            # [B, KV, G*T, T]
    future = torch.ones(T, T, dtype=torch.bool).triu(
        diagonal=1).repeat(G, 1)    # [G*T, T]
    scores = scores.masked_fill(future, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)

    # 8. mix values, 9. un-stack, back to tokens-first, join heads, 10. output projection
    # [B, KV, G*T, D]
    out = probs @ v
    out = out.view(B, KV, G, T, D).permute(
        0, 3, 1, 2, 4).reshape(B, T, H * D)   # [B, T, H*D]
    # [B, T, hidden]
    return out @ weights[p + "o_proj.weight"].T


def mlp(x, weights, layer):
    """SwiGLU MLP. x: [B, T, hidden] (already normalized) -> [B, T, hidden]."""
    p = f"model.layers.{layer}.mlp."
    gate = x @ weights[p + "gate_proj.weight"].T        # [B, T, intermediate]
    up = x @ weights[p + "up_proj.weight"].T            # [B, T, intermediate]
    # [B, T, hidden]
    return (F.silu(gate) * up) @ weights[p + "down_proj.weight"].T


def decoder_layer(x, weights, layer, cfg, cos, sin):
    """One transformer layer. x: [B, T, hidden] (residual stream) -> [B, T, hidden]."""
    p = f"model.layers.{layer}."
    eps = cfg["rms_norm_eps"]
    # input layer normalisation
    h = rms_norm(x, weights[p + "input_layernorm.weight"], eps)
    x = x + attention(h, weights, layer, cfg, cos, sin)  # the core attention
    # post attention layernorm, the input to the MLP is normalised
    h = rms_norm(x, weights[p + "post_attention_layernorm.weight"], eps)
    # the mlp output is added to the orignal input vector
    x = x + mlp(h, weights, layer)
    return x



def forward(input_ids, weights, cfg, logits_to_keep=0):
    """input_ids: [B, T] token IDs -> logits [B, n, vocab] for the last n = logits_to_keep positions
    (logits_to_keep=0 means all T positions)."""
    B, T = input_ids.shape
    assert 0 <= logits_to_keep <= T, f"logits_to_keep={logits_to_keep} but sequence has {T} tokens"

    x = embed(input_ids, weights)                                                  # [B, T, hidden]
    cos, sin = rope_cos_sin(torch.arange(T), cfg["head_dim"], cfg["rope_theta"], dtype=x.dtype)
    for layer in range(cfg["num_hidden_layers"]):
        x = decoder_layer(x, weights, layer, cfg, cos, sin)

    if logits_to_keep > 0:
        x = x[:, -logits_to_keep:, :]                                        # [B, n, hidden]
    x = rms_norm(x, weights["model.norm.weight"], cfg["rms_norm_eps"])

    if cfg.get("tie_word_embeddings", False):
        head = weights["model.embed_tokens.weight"]                          # tied: reuse embeddings
    else:
        head = weights["lm_head.weight"]                                     # untied: own matrix
    return x @ head.T   


def load_eos_ids(model_dir=MODEL_DIR):
    """End-of-sequence token IDs from generation_config.json (an int or a list)."""
    eos = json.loads((Path(model_dir) / "generation_config.json").read_text())["eos_token_id"]
    return set(eos) if isinstance(eos, list) else {eos}

@torch.inference_mode()
def greedy_stream(input_ids, weights, cfg, max_new_tokens, eos_ids=()):
    """input_ids: [1, T] prompt. Yields each new token ID as soon as it is chosen."""
    for _ in range(max_new_tokens):
        logits = forward(input_ids, weights, cfg, logits_to_keep=1)          # [1, 1, vocab]
        next_id = logits[0, -1].argmax().item()
        yield next_id
        input_ids = torch.cat([input_ids, torch.tensor([[next_id]], dtype=input_ids.dtype)], dim=1)
        if next_id in eos_ids:
            return

def greedy_generate(input_ids, weights, cfg, max_new_tokens, eos_ids=()):
    """Same as greedy_stream, but returns all new token IDs at once as a list."""
    return list(greedy_stream(input_ids, weights, cfg, max_new_tokens, eos_ids))                                                    # [B, n or T, vocab]
