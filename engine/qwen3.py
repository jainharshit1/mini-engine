import json, torch
from pathlib import Path
from safetensors.torch import load_file
import math
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]          # the project folder (D:\mini-engine)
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
    speed = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))   # [head_dim/2]
    angle = positions.float()[:, None] * speed[None, :]                         # [T, head_dim/2]
    angle = torch.cat([angle, angle], dim=-1)                                   # [T, head_dim]
    return angle.cos().to(dtype), angle.sin().to(dtype)

def rotate_half(x):
    """[..., d] -> [..., d]: first half a, second half b  ->  [-b, a]."""
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    return torch.cat([-second, first], dim=-1)

def apply_rope(x, cos, sin):
    """x: [B, T, heads, head_dim]; cos, sin: [T, head_dim] -> same shape as x."""
    cos, sin = cos[:, None, :], sin[:, None, :]       # [T, 1, head_dim]: same angles for every head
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
    q = q.view(B, T, KV, G, D).permute(0, 2, 3, 1, 4).reshape(B, KV, G * T, D)   # [B, KV, G*T, D]
    k = k.transpose(1, 2)                                                        # [B, KV, T, D]
    v = v.transpose(1, 2)                                                        # [B, KV, T, D]

    # 5. scores, 6. causal mask (repeated for each group member), 7. softmax
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(D)                            # [B, KV, G*T, T]
    future = torch.ones(T, T, dtype=torch.bool).triu(diagonal=1).repeat(G, 1)    # [G*T, T]
    scores = scores.masked_fill(future, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)

    # 8. mix values, 9. un-stack, back to tokens-first, join heads, 10. output projection
    out = probs @ v                                                              # [B, KV, G*T, D]
    out = out.view(B, KV, G, T, D).permute(0, 3, 1, 2, 4).reshape(B, T, H * D)   # [B, T, H*D]
    return out @ weights[p + "o_proj.weight"].T                                  # [B, T, hidden]

def mlp(x, weights, layer):
    """SwiGLU MLP. x: [B, T, hidden] (already normalized) -> [B, T, hidden]."""
    p = f"model.layers.{layer}.mlp."
    gate = x @ weights[p + "gate_proj.weight"].T        # [B, T, intermediate]
    up = x @ weights[p + "up_proj.weight"].T            # [B, T, intermediate]
    return (F.silu(gate) * up) @ weights[p + "down_proj.weight"].T   # [B, T, hidden]

def decoder_layer(x, weights, layer, cfg, cos, sin):
    """One transformer layer. x: [B, T, hidden] (residual stream) -> [B, T, hidden]."""
    p = f"model.layers.{layer}."
    eps = cfg["rms_norm_eps"]
    h = rms_norm(x, weights[p + "input_layernorm.weight"], eps) #input layer normalisation
    x = x + attention(h, weights, layer, cfg, cos, sin) # the core attention
    h = rms_norm(x, weights[p + "post_attention_layernorm.weight"], eps) #post attention layernorm, the input to the MLP is normalised
    x = x + mlp(h, weights, layer) # the mlp output is added to the orignal input vector
    return x