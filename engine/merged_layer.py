"""Merged GPU jobs: the small operations of a transformer layer, joined into a few kernels by PyTorch's compiler.
See architecture_docs/gpu.md, "Merged GPU jobs".

Why: written as ordinary PyTorch, one layer is about 53 GPU jobs. RMSNorm alone is 8 (convert, square, mean, add eps,
1/sqrt, multiply, convert, multiply), and every job writes its whole result to memory for the next one to read back.
torch.compile reads a function ahead of time and writes one kernel that does several of these steps in one go.

What is compiled: the two stretches of a layer that are only math, and the final scores. Between them, not compiled:
    before_attention -> write K and V into the cache -> the attention kernel -> after_attention
The cache write stays outside because a compiled function treats its inputs as unchanging; the attention kernel is
FlashInfer's, already one job. The weights are arguments, so all layers share the same compiled code.
"""
import torch
from engine.config import AUTO, OFF
from engine.qwen3 import apply_rope, lm_head, mlp_from_weights, rms_norm

# (new tokens N, requests R) tried at startup, so that the compiler never has to stop a running engine. Per function it
# makes one version for the first size it sees, one for all other sizes, and special ones where a size is 1.
MAX_COMPILED_VERSIONS = 64            # per function; a model needs about 5, PyTorch would stop with an error after 8
SIZES_TO_COMPILE = ((9, 3), (11, 4), (13, 5), (9, 1), (11, 1), (1, 1))


def before_attention(x, input_norm, W_qkv, q_norm, k_norm, cos, sin, eps, num_heads, num_kv_heads, head_dim):
    """x: [N, hidden] -> q [N, H, D] and k, v [N, KV, D], normalized and rotated: ready for the cache and the kernel."""
    N, H, KV, D = x.shape[0], num_heads, num_kv_heads, head_dim
    q, k, v = (rms_norm(x, input_norm, eps) @ W_qkv.T).split([H * D, KV * D, KV * D], dim=-1)
    q = apply_rope(rms_norm(q.view(N, H, D), q_norm, eps), cos, sin)
    k = apply_rope(rms_norm(k.view(N, KV, D), k_norm, eps), cos, sin)
    return q, k, v.view(N, KV, D)


def before_attention_last_layer(x, last_token_index_of_req, input_norm, W_qkv, q_norm, k_norm, cos, sin, eps,
                                num_heads, num_kv_heads, head_dim):
    """The same for the last layer of a step with prefills: K and V for all N tokens (the cache needs them), queries
    only for each request's last token. x: [N, hidden] -> q [R, H, D] and k, v [N, KV, D]."""
    N, R, H, KV, D = x.shape[0], last_token_index_of_req.shape[0], num_heads, num_kv_heads, head_dim
    x = rms_norm(x, input_norm, eps)
    q = x[last_token_index_of_req] @ W_qkv[:H * D].T
    k, v = (x @ W_qkv[H * D:].T).split([KV * D, KV * D], dim=-1)
    q = apply_rope(rms_norm(q.view(R, H, D), q_norm, eps), cos[last_token_index_of_req], sin[last_token_index_of_req])
    k = apply_rope(rms_norm(k.view(N, KV, D), k_norm, eps), cos, sin)
    return q, k, v.view(N, KV, D)


def after_attention(x, attention_out, W_o, post_attention_norm, W_gate_up, W_down, eps):
    """x: [N, hidden] (what entered the layer), attention_out: [N, H, D] -> [N, hidden], the layer's output."""
    x = x + attention_out.flatten(1) @ W_o.T
    return x + mlp_from_weights(rms_norm(x, post_attention_norm, eps), W_gate_up, W_down)


def final_scores(x, final_norm, W_lm_head, eps):
    """x: [R, hidden] after the last layer -> logits [R, vocab]."""
    return rms_norm(x, final_norm, eps) @ W_lm_head.T


torch._dynamo.config.recompile_limit = MAX_COMPILED_VERSIONS
# compiled once per process, at the first call, and shared by every engine
_compiled_before_attention = torch.compile(before_attention, fullgraph=True)
_compiled_before_attention_last_layer = torch.compile(before_attention_last_layer, fullgraph=True)
_compiled_after_attention = torch.compile(after_attention, fullgraph=True)
_compiled_final_scores = torch.compile(final_scores, fullgraph=True)


class MergedLayer:
    def __init__(self, cfg):
        self.cfg, self.last_layer = cfg, cfg["num_hidden_layers"] - 1
        self.eps = cfg["rms_norm_eps"]
        self.head_sizes = (cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"])

    def run(self, x, weights, layer, cos, sin, cache, step, attention_backend, is_last_layer):
        """One whole layer where every token has a query: [N, hidden] -> [N, hidden]."""
        w = lambda name: weights[f"model.layers.{layer}.{name}.weight"]
        q, k, v = _compiled_before_attention(x, w("input_layernorm"), w("self_attn.qkv_proj"), w("self_attn.q_norm"),
                                             w("self_attn.k_norm"), cos, sin, self.eps, *self.head_sizes)
        cache.k[layer][step.cache_slot_of_token] = k
        cache.v[layer][step.cache_slot_of_token] = v
        attention_out = attention_backend.run(q, layer, cache, is_last_layer)                     # [N, H, D]
        return _compiled_after_attention(x, attention_out, w("self_attn.o_proj"), w("post_attention_layernorm"),
                                         w("mlp.gate_up_proj"), w("mlp.down_proj"), self.eps)


    def run_last_layer_of_prefill(self, x, weights, cos, sin, cache, step, attention_backend):
        """The last layer when only each request's last token matters afterwards: [N, hidden] -> [R, hidden]."""
        w = lambda name: weights[f"model.layers.{self.last_layer}.{name}.weight"]
        q, k, v = _compiled_before_attention_last_layer(
            x, step.last_token_index_of_req, w("input_layernorm"), w("self_attn.qkv_proj"), w("self_attn.q_norm"),
            w("self_attn.k_norm"), cos, sin, self.eps, *self.head_sizes)
        cache.k[self.last_layer][step.cache_slot_of_token] = k
        cache.v[self.last_layer][step.cache_slot_of_token] = v
        attention_out = attention_backend.run(q, self.last_layer, cache, True)                    # [R, H, D]
        return _compiled_after_attention(x[step.last_token_index_of_req], attention_out, w("self_attn.o_proj"),
                                         w("post_attention_layernorm"), w("mlp.gate_up_proj"), w("mlp.down_proj"), self.eps)

    def final_scores(self, x, weights):
        """[R, hidden] -> logits [R, vocab]."""
        return _compiled_final_scores(x, weights["model.norm.weight"], lm_head(weights, self.cfg), self.eps)

    @torch.inference_mode()
    def compile_ahead(self, weights):
        """Call every compiled function with made-up inputs of the sizes in SIZES_TO_COMPILE. The functions only
        compute, so no request and no cache is touched. The inputs are fresh tensors like the real ones: a slice of
        another tensor would count as something different for the compiler. Quick if another engine of this process did it already."""
        w = lambda name: weights[f"model.layers.{self.last_layer}.{name}.weight"]
        before = (w("input_layernorm"), w("self_attn.qkv_proj"), w("self_attn.q_norm"), w("self_attn.k_norm"))
        after = (w("self_attn.o_proj"), w("post_attention_layernorm"), w("mlp.gate_up_proj"), w("mlp.down_proj"), self.eps)
        embedding = weights["model.embed_tokens.weight"]
        for num_tokens, num_reqs in SIZES_TO_COMPILE:
            x, x_of_req = (embedding.new_ones(rows, embedding.shape[1]) for rows in (num_tokens, num_reqs))
            position, last_token_index_of_req = (torch.arange(rows, device=x.device) for rows in (num_tokens, num_reqs))
            cos, sin = weights["rope.cos_table"][position], weights["rope.sin_table"][position]
            q, _, _ = _compiled_before_attention(x, *before, cos, sin, self.eps, *self.head_sizes)
            _compiled_after_attention(x, q, *after)
            q, _, _ = _compiled_before_attention_last_layer(x, last_token_index_of_req, *before, cos, sin, self.eps,
                                                            *self.head_sizes)
            self.final_scores(_compiled_after_attention(x_of_req, q, *after), weights)


def make_merged_layer(mode, cfg, device):
    """mode: "off", "on", or "auto" (on a GPU: yes; on a CPU: no, it would need a C++ compiler and gain little).
    Returns a MergedLayer, or None = run the layers as ordinary PyTorch."""
    if mode == OFF or (mode == AUTO and device.type != "cuda"):
        return None
    return MergedLayer(cfg)
