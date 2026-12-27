import json
import torch
from pathlib import Path
from safetensors.torch import load_file
import math
import torch.nn.functional as F
from engine.sampling_params import SamplingParams
from engine.attention_backends import TorchAttentionBackend
from engine.config import ROOT, load_settings  # noqa: F401  (ROOT: tests import it from here)


def load_config(model_dir=None):
    """The model's config.json. model_dir None = MINI_ENGINE_MODEL_DIR from config.env."""
    model_dir = load_settings().model_dir if model_dir is None else model_dir
    return json.loads((Path(model_dir) / "config.json").read_text())


def load_weights(model_dir=None, dtype=None, device=None):
    """Load the checkpoint in `dtype` onto `device`, merge projections, and add the RoPE table.
    None = MINI_ENGINE_MODEL_DIR / MINI_ENGINE_DTYPE / MINI_ENGINE_DEVICE from config.env."""
    settings = load_settings()
    model_dir = settings.model_dir if model_dir is None else model_dir
    dtype = settings.torch_dtype if dtype is None else dtype
    device = settings.torch_device if device is None else device
    weights = load_file(str(Path(model_dir) / "model.safetensors"), device=str(device))
    weights = {weight_name: weight_tensor.to(dtype) for weight_name, weight_tensor in weights.items()}
    merge_projections(weights)
    add_rope_table(weights, load_config(model_dir))
    return weights


def merge_projections(weights):
    """Join matrices that read the same input into one matrix, so each is one multiply:
    q/k/v -> qkv_proj [(H + 2*KV) * D, hidden] = [4096, 1024]
    gate/up -> gate_up_proj [2 * intermediate, hidden] = [6144, 1024]
    Same numbers, stacked by rows; the separate entries are removed (no extra memory)."""
    layer_ids = sorted({int(name.split(".")[2]) for name in weights if name.startswith("model.layers.")})
    for layer in layer_ids:
        a = f"model.layers.{layer}.self_attn."
        weights[a + "qkv_proj.weight"] = torch.cat([weights.pop(a + "q_proj.weight"),
                                                    weights.pop(a + "k_proj.weight"),
                                                    weights.pop(a + "v_proj.weight")], dim=0)
        m = f"model.layers.{layer}.mlp."
        weights[m + "gate_up_proj.weight"] = torch.cat([weights.pop(m + "gate_proj.weight"),
                                                        weights.pop(m + "up_proj.weight")], dim=0)
    return weights


def add_rope_table(weights, cfg, max_positions=None):
    """Precompute cos, sin for every position once: [max_positions, head_dim] each.
    Each step then just picks its rows: cos_table[position_of_token]."""
    max_positions = max_positions or cfg["max_position_embeddings"]
    dtype, device = weights["model.embed_tokens.weight"].dtype, weights["model.embed_tokens.weight"].device
    cos, sin = rope_cos_sin(torch.arange(max_positions), cfg["head_dim"], cfg["rope_theta"], dtype=dtype)
    weights["rope.cos_table"], weights["rope.sin_table"] = cos.to(device), sin.to(device)   # computed on the CPU, so equal everywhere
    return weights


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

def lm_head(weights, cfg):
    """The output matrix: the embedding table if the model ties them, else lm_head."""
    if cfg.get("tie_word_embeddings", False):
        return weights["model.embed_tokens.weight"]
    return weights["lm_head.weight"]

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

    # 1. one merged projection, split into q, k, v, then cut into heads (tokens-first)
    qkv = x @ weights[p + "qkv_proj.weight"].T                  # [B, T, (H + 2*KV) * D]
    q, k, v = qkv.split([H * D, KV * D, KV * D], dim=-1)
    q = q.view(B, T, H, D)
    k = k.view(B, T, KV, D)
    v = v.view(B, T, KV, D)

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
    future = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(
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
    return mlp_from_weights(x, weights[p + "gate_up_proj.weight"], weights[p + "down_proj.weight"])


def mlp_from_weights(x, W_gate_up, W_down):
    """The same with the layer's two matrices given directly. x: [..., hidden] -> [..., hidden]."""
    gate, up = (x @ W_gate_up.T).chunk(2, dim=-1)       # [..., intermediate] each
    return (F.silu(gate) * up) @ W_down.T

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
    cos, sin = weights["rope.cos_table"][:T], weights["rope.sin_table"][:T]        # [T, head_dim]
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


def load_eos_ids(model_dir=None):
    """End-of-sequence token IDs from generation_config.json (an int or a list)."""
    model_dir = load_settings().model_dir if model_dir is None else model_dir
    eos = json.loads((Path(model_dir) / "generation_config.json").read_text())["eos_token_id"]
    return set(eos) if isinstance(eos, list) else {eos}

@torch.inference_mode()
def greedy_stream(input_ids, weights, cfg, max_new_tokens, eos_ids=()):
    """input_ids: [1, T] prompt. Yields each new token ID as soon as it is chosen."""
    for _ in range(max_new_tokens):
        logits = forward(input_ids, weights, cfg, logits_to_keep=1)          # [1, 1, vocab]
        next_id = logits[0, -1].argmax().item()
        yield next_id
        input_ids = torch.cat([input_ids, input_ids.new_tensor([[next_id]])], dim=1)
        if next_id in eos_ids:
            return

def greedy_generate(input_ids, weights, cfg, max_new_tokens, eos_ids=()):
    """Same as greedy_stream, but returns all new token IDs at once as a list."""
    return list(greedy_stream(input_ids, weights, cfg, max_new_tokens, eos_ids))    


def attention_step(x, weights, layer, cfg, cos, sin, cache, step, attention_backend,
                   is_last_layer=False):
    """Cached attention for one engine step.
    x: [N, hidden] = all new tokens of all requests, flattened (already normalized).
    step: StepInput, on the same device as x.
    attention_backend: does step C (engine/attention_backends.py); already planned for this step.
    cache: BlockPool (paged): k, v are [layers, num_blocks * block_size, KV, D].
    Every token's K and V are computed and written to the cache (future steps read them).
    Queries: every token normally; in the last layer only each request's last token, because
    nothing else uses the other tokens' attention output there.
    Returns [Q, hidden]: Q = N normally, Q = R (one row per request) when is_last_layer."""
    N = x.shape[0]
    H, KV, D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    eps = cfg["rms_norm_eps"]
    p = f"model.layers.{layer}.self_attn."

    # A. one merged weight [(H + 2*KV) * D, hidden]: rows 0..H*D-1 make q, the rest make k and v.
    #    K and V for ALL N tokens (the cache needs every one); queries only where used.
    W_qkv = weights[p + "qkv_proj.weight"]
    query_token_index = step.last_token_index_of_req if is_last_layer else slice(None)   # [R] or all N
    if is_last_layer:
        q = x[query_token_index] @ W_qkv[:H * D].T                            # [R, H*D]
        k_v = x @ W_qkv[H * D:].T                                             # [N, 2*KV*D]
    else:
        q, k_v = (x @ W_qkv.T).split([H * D, 2 * KV * D], dim=-1)            # one multiply
    k, v = k_v.split(KV * D, dim=-1)
    num_queries_in_step = q.shape[0]                                          # Q = R or N
    k = apply_rope(rms_norm(k.view(N, KV, D), weights[p + "k_norm.weight"], eps), cos, sin)
    v = v.view(N, KV, D)
    q = apply_rope(rms_norm(q.view(num_queries_in_step, H, D), weights[p + "q_norm.weight"], eps),
                   cos[query_token_index], sin[query_token_index])            # [Q, H, D]

    # B. write: all N new keys/values at once; token i goes to pool row cache_slot_of_token[i]
    cache.k[layer][step.cache_slot_of_token] = k                              # [N, KV, D]
    cache.v[layer][step.cache_slot_of_token] = v

    # C. every query attends to its request's positions 0 .. itself, read from the pool through the block tables
    out = attention_backend.run(q, layer, cache, is_last_layer)               # [Q, H, D]

    # D. output projection: all queries at once
    return out.reshape(num_queries_in_step, H * D) @ weights[p + "o_proj.weight"].T   # [Q, hidden]


def forward_batch(step, weights, cfg, cache, attention_backend=None, merged_layer=None):
    """One engine step on a prepared StepInput. Returns logits [R, vocab], one row per request, on the
    weights' device. attention_backend None = the plain torch one.
    merged_layer: a MergedLayer (engine/merged_layer.py) = fewer, bigger GPU jobs; None = ordinary PyTorch."""
    attention_backend = attention_backend or TorchAttentionBackend(cfg, cache)
    step = step.to(cache.device)                                               # CPU -> GPU (nothing to copy on the CPU)
    for num_tokens_cached_of_req, num_new_tokens_of_req in zip(step.num_tokens_cached_of_req, step.num_new_tokens_of_req):
        end = num_tokens_cached_of_req + num_new_tokens_of_req
        assert num_new_tokens_of_req > 0, "a scheduled request must have at least one new token"
        assert end <= cache.max_len_cache, f"request needs {end} positions, max_len_cache is {cache.max_len_cache}"

    attention_backend.plan_step(step)                                          # once: every layer has the same layout
    return compute_logits(step, weights, cfg, cache, attention_backend, merged_layer)


def compute_logits(step, weights, cfg, cache, attention_backend, merged_layer=None):
    """The model itself: only work for the device, no decision and no copy from the CPU, so that a decode step can
    be recorded (engine/decode_graph.py). step: a StepInput on the device, or DecodeInputBuffers.
    The attention is already planned. Returns logits [R, vocab]."""
    x = embed(step.step_inp_tok_ids, weights)                                  # [N, hidden]
    cos = weights["rope.cos_table"][step.position_of_token]                   # [N, head_dim]
    sin = weights["rope.sin_table"][step.position_of_token]
    eps = cfg["rms_norm_eps"]
    num_layers = cfg["num_hidden_layers"]
    every_token_is_a_last_token = isinstance(step.last_token_index_of_req, slice)     # a recorded decode step

    for layer in range(num_layers):
        p = f"model.layers.{layer}."
        is_last_layer = layer == num_layers - 1
        if merged_layer is not None:                                           # the same math in fewer GPU jobs
            if is_last_layer and not every_token_is_a_last_token:
                x = merged_layer.run_last_layer_of_prefill(x, weights, cos, sin, cache, step, attention_backend)
            else:
                x = merged_layer.run(x, weights, layer, cos, sin, cache, step, attention_backend, is_last_layer)
            continue
        h = rms_norm(x, weights[p + "input_layernorm.weight"], eps)
        a = attention_step(h, weights, layer, cfg, cos, sin, cache, step, attention_backend,
                           is_last_layer)                                      # [N or R, hidden]
        if is_last_layer:
            x = x[step.last_token_index_of_req]           # last layer: only each request's last token continues
        x = x + a
        h = rms_norm(x, weights[p + "post_attention_layernorm.weight"], eps)
        x = x + mlp(h, weights, layer)

    if merged_layer is not None:
        return merged_layer.final_scores(x, weights)                           # [R, vocab]
    x = rms_norm(x, weights["model.norm.weight"], eps)                         # [R, hidden]
    return x @ lm_head(weights, cfg).T                                         # [R, vocab]


def generate_stream(prompts, params, weights, cfg, cache, eos_ids=()):
    """Run all prompts together and yield (request_index, token_id) as each token is chosen.
    prompts: list of token-ID lists.
    params: one SamplingParams for every prompt, or a list with one per prompt.
    A thin wrapper around LLMEngine: every prompt is added at the start, with a token budget
    big enough to admit them all in the first step (continuous batching is in LLMEngine.step).
    The engine is made in this call, the first token is computed at the first next(): so whoever times the
    tokens does not count the engine's startup."""
    from engine.llm_engine import LLMEngine            # here, not at the top: llm_engine imports this file
    params_of_req = list(params) if isinstance(params, (list, tuple)) else [params] * len(prompts)
    if len(params_of_req) != len(prompts):
        raise ValueError(f"{len(prompts)} prompts but {len(params_of_req)} SamplingParams")
    if not prompts:
        return iter(())
    engine = LLMEngine(weights, cfg, eos_token_ids=eos_ids, max_num_seqs=len(prompts),
                       max_num_batched_tokens=sum(len(p) for p in prompts),
                       max_waiting=len(prompts), cache=cache)
    for i, (prompt, request_params) in enumerate(zip(prompts, params_of_req)):
        engine.add_request(i, prompt, request_params)
    return _stream_all_tokens(engine)


def _stream_all_tokens(engine):
    """Step the engine until every request is finished, yielding (request_id, token_id)."""
    try:
        while engine.has_unfinished_requests():
            for output in engine.step():
                yield output.request_id, output.token_id
    finally:                                            # the caller stopped early: give the slots back
        for request_id in list(engine.scheduler.requests):
            engine.abort_request(request_id)


def greedy_stream_batch(prompts, weights, cfg, cache, max_new_tokens, eos_ids=()):
    """Greedy decoding for every prompt (temperature 0): generate_stream with fixed settings."""
    params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    return generate_stream(prompts, params, weights, cfg, cache, eos_ids)


def generate_cached(prompts, weights, cfg, cache, max_new_tokens, eos_ids=()):
    """Same as greedy_stream_batch, but returns one list of new token IDs per prompt."""
    outputs = [[] for _ in prompts]
    for i, token_id in greedy_stream_batch(prompts, weights, cfg, cache, max_new_tokens, eos_ids):
        outputs[i].append(token_id)
    return outputs                                                # [B, n or T, vocab]
