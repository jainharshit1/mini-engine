"""A tiny random Qwen3-shaped model for fast tests (no download needed)."""
import torch
from engine.qwen3 import merge_projections, add_rope_table

CFG = dict(num_hidden_layers=3, hidden_size=64, num_attention_heads=4, num_key_value_heads=2,
           head_dim=16, intermediate_size=96, vocab_size=50, rms_norm_eps=1e-6,
           rope_theta=10000.0, tie_word_embeddings=True, max_position_embeddings=256)


def make_tiny_weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3
    c = CFG
    H, KV, D, d, I = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], c["hidden_size"], c["intermediate_size"]
    W = {"model.embed_tokens.weight": r(c["vocab_size"], d), "model.norm.weight": 1 + r(d)}
    for l in range(c["num_hidden_layers"]):
        p = f"model.layers.{l}."
        W.update({p + "input_layernorm.weight": 1 + r(d), p + "post_attention_layernorm.weight": 1 + r(d),
                  p + "self_attn.q_proj.weight": r(H * D, d), p + "self_attn.k_proj.weight": r(KV * D, d),
                  p + "self_attn.v_proj.weight": r(KV * D, d), p + "self_attn.o_proj.weight": r(d, H * D),
                  p + "self_attn.q_norm.weight": 1 + r(D), p + "self_attn.k_norm.weight": 1 + r(D),
                  p + "mlp.gate_proj.weight": r(I, d), p + "mlp.up_proj.weight": r(I, d),
                  p + "mlp.down_proj.weight": r(d, I)})
    return add_rope_table(merge_projections(W), CFG)
