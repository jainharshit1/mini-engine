import torch, pytest
from engine.config import load_settings
from engine.qwen3 import (load_config, load_weights, rms_norm, ROOT,
                          embed, rope_cos_sin, apply_rope, attention,
                          mlp, decoder_layer, forward, greedy_generate)
CFG = load_config()
W = load_weights(dtype=torch.float32, device="cpu")   # the references are FP32 on the CPU, whatever config.env says
REFS = torch.load(ROOT / "reference" / "reference_fp32.pt")

def test_weight_shapes():
    d, h, kv = CFG["hidden_size"], CFG["num_attention_heads"], CFG["num_key_value_heads"]
    hd, ff, p = CFG["head_dim"], CFG["intermediate_size"], "model.layers.0."
    assert W["model.embed_tokens.weight"].shape == (CFG["vocab_size"], d)
    assert W[p + "self_attn.qkv_proj.weight"].shape == ((h + 2 * kv) * hd, d)     # q, k, v stacked
    assert W[p + "self_attn.o_proj.weight"].shape == (d, h * hd)
    assert W[p + "self_attn.q_norm.weight"].shape == (hd,)
    assert W[p + "self_attn.k_norm.weight"].shape == (hd,)
    assert W[p + "mlp.gate_up_proj.weight"].shape == (2 * ff, d)                  # gate, up stacked
    assert W[p + "mlp.down_proj.weight"].shape == (d, ff)
    if CFG["tie_word_embeddings"]:
        assert "lm_head.weight" not in W or torch.equal(W["lm_head.weight"], W["model.embed_tokens.weight"])

def test_merged_weights_match_checkpoint():
    """qkv_proj / gate_up_proj are exactly the checkpoint's matrices stacked by rows."""
    from safetensors import safe_open
    h, kv, hd, ff = CFG["num_attention_heads"], CFG["num_key_value_heads"], CFG["head_dim"], CFG["intermediate_size"]
    p = "model.layers.0."
    with safe_open(str(load_settings().model_dir / "model.safetensors"), "pt") as f:
        raw = lambda name: f.get_tensor(p + name).to(W[p + "self_attn.qkv_proj.weight"].dtype)
        qkv, gate_up = W[p + "self_attn.qkv_proj.weight"], W[p + "mlp.gate_up_proj.weight"]
        assert torch.equal(qkv[:h * hd], raw("self_attn.q_proj.weight"))
        assert torch.equal(qkv[h * hd:(h + kv) * hd], raw("self_attn.k_proj.weight"))
        assert torch.equal(qkv[(h + kv) * hd:], raw("self_attn.v_proj.weight"))
        assert torch.equal(gate_up[:ff], raw("mlp.gate_proj.weight"))
        assert torch.equal(gate_up[ff:], raw("mlp.up_proj.weight"))


def test_rope_table_matches_rope_cos_sin():
    """The precomputed table holds exactly what rope_cos_sin computes, row by row."""
    positions = torch.tensor([0, 1, 5, 37, 1000])
    cos, sin = rope_cos_sin(positions, CFG["head_dim"], CFG["rope_theta"])
    assert torch.equal(W["rope.cos_table"][positions], cos)
    assert torch.equal(W["rope.sin_table"][positions], sin)


def test_rms_norm_small_example():
    got = rms_norm(torch.tensor([[3.0, 4.0]]), torch.tensor([1.0, 2.0]), 0.0)
    want = torch.tensor([[0.8485, 2.2627]])
    assert (got - want).abs().max().item() < 1e-3

@pytest.mark.parametrize("ref", REFS, ids=lambda r: r["name"])
def test_rms_norm_matches_hf(ref):
    x = ref["acts"]["layer0.input_layernorm.in"]
    want = ref["acts"]["layer0.input_layernorm.out"]
    got = rms_norm(x, W["model.layers.0.input_layernorm.weight"], CFG["rms_norm_eps"])
    assert got.shape == want.shape
    assert (got - want).abs().max().item() < 1e-5

@pytest.mark.parametrize("ref", REFS, ids=lambda r: r["name"])
def test_embedding_matches_hf(ref):
    got = embed(ref["input_ids"], W)
    assert torch.equal(got, ref["acts"]["embed.out"])

@pytest.mark.parametrize("ref", REFS, ids=lambda r: r["name"])
def test_rope_cos_sin_matches_hf(ref):
    T = ref["input_ids"].shape[1]
    print(ref["acts"].keys())
    cos, sin = rope_cos_sin(torch.arange(T), CFG["head_dim"], CFG["rope_theta"])
    assert (cos - ref["acts"]["rope_cos"][0]).abs().max().item() < 1e-5
    assert (sin - ref["acts"]["rope_sin"][0]).abs().max().item() < 1e-5

def test_apply_rope_matches_hf():
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    torch.manual_seed(0)
    T, hd = 50, CFG["head_dim"]
    q = torch.randn(1, T, CFG["num_attention_heads"], hd)      # our layout: [B, T, heads, hd]
    k = torch.randn(1, T, CFG["num_key_value_heads"], hd)
    cos, sin = rope_cos_sin(torch.arange(T), hd, CFG["rope_theta"])
    q_ours, k_ours = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    q_hf, k_hf = apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos[None], sin[None])
    assert (q_ours - q_hf.transpose(1, 2)).abs().max().item() < 1e-5
    assert (k_ours - k_hf.transpose(1, 2)).abs().max().item() < 1e-5

def test_rope_properties():
    torch.manual_seed(0)
    hd = CFG["head_dim"]
    q, k = torch.randn(1, 1, 1, hd), torch.randn(1, 1, 1, hd)
    cos, sin = rope_cos_sin(torch.arange(200), hd, CFG["rope_theta"])
    def rot(x, p):
        return apply_rope(x, cos[p:p + 1], sin[p:p + 1])
    def score(m, n):
        return (rot(q, m) * rot(k, n)).sum()
    assert torch.allclose(rot(q, 7).norm(), q.norm(), atol=1e-5)        # length unchanged
    assert torch.allclose(score(5, 3), score(105, 103), atol=1e-4)      # depends only on distance
    assert not torch.allclose(score(5, 3), score(5, 150), atol=1e-2)    # different distance, different score

@pytest.mark.parametrize("ref", REFS, ids=lambda r: r["name"])
def test_attention_matches_hf(ref):
    x = ref["acts"]["layer0.self_attn.in"]
    want = ref["acts"]["layer0.self_attn.out"]
    T = x.shape[1]
    cos, sin = rope_cos_sin(torch.arange(T), CFG["head_dim"], CFG["rope_theta"])
    got = attention(x, W, 0, CFG, cos, sin)
    assert got.shape == want.shape
    assert (got - want).abs().max().item() < 1e-4

def test_attention_is_causal():
    torch.manual_seed(0)
    T = 10
    x = torch.randn(1, T, CFG["hidden_size"])
    cos, sin = rope_cos_sin(torch.arange(T), CFG["head_dim"], CFG["rope_theta"])
    out1 = attention(x, W, 0, CFG, cos, sin)
    x2 = x.clone()
    x2[:, 7:] = torch.randn(1, T - 7, CFG["hidden_size"])      # change only tokens 7, 8, 9
    out2 = attention(x2, W, 0, CFG, cos, sin)
    assert torch.allclose(out1[:, :7], out2[:, :7], atol=1e-5)  # tokens 0–6 unchanged
    assert not torch.allclose(out1[:, 7:], out2[:, 7:], atol=1e-3)

@pytest.mark.parametrize("ref", REFS, ids=lambda r: r["name"])
def test_mlp_matches_hf(ref):
    x = ref["acts"]["layer0.mlp.in"]
    want = ref["acts"]["layer0.mlp.out"]
    got = mlp(x, W, 0)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)

@pytest.mark.parametrize("ref", REFS, ids=lambda r: r["name"])
def test_every_layer_matches_hf(ref):
    acts = ref["acts"]
    T = acts["layer0.in"].shape[1]
    cos, sin = rope_cos_sin(torch.arange(T), CFG["head_dim"], CFG["rope_theta"])
    for i in range(CFG["num_hidden_layers"]):
        got = decoder_layer(acts[f"layer{i}.in"], W, i, CFG, cos, sin)
        torch.testing.assert_close(got, acts[f"layer{i}.out"], rtol=1e-4, atol=1e-4,
                                   msg=lambda m: f"layer {i}: {m}")

@pytest.mark.parametrize("ref", REFS, ids=lambda r: r["name"])
def test_forward_matches_hf(ref):
    ids, want = ref["ids"], ref["logits"]
    with torch.inference_mode():
        got = forward(ids, W, CFG)                          # all positions
        last1 = forward(ids, W, CFG, logits_to_keep=1)
        last3 = forward(ids, W, CFG, logits_to_keep=3)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
    assert last1.shape[1] == 1 and last3.shape[1] == 3
    torch.testing.assert_close(last1, got[:, -1:], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(last3, got[:, -3:], rtol=1e-4, atol=1e-4)

def test_logits_to_keep_rejects_bad_values():
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(AssertionError):
        forward(ids, W, CFG, logits_to_keep=4)              # more positions than tokens
    with pytest.raises(AssertionError):
        forward(ids, W, CFG, logits_to_keep=-1)


@pytest.mark.parametrize("ref", REFS, ids=lambda r: r["name"])
def test_forward_matches_hf(ref):
    input_ids, want = ref["input_ids"], ref["logits"]
    with torch.inference_mode():
        got = forward(input_ids, W, CFG)
        last = forward(input_ids, W, CFG, logits_to_keep=1)
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(last, got[:, -1:], rtol=1e-4, atol=1e-4)    # shortcut = full version

@pytest.mark.parametrize("ref", REFS, ids=lambda r: r["name"])
def test_greedy_matches_hf(ref):
    prompt = ref["input_ids"]                                    # [1, T]
    want = ref["greedy_ids"].flatten()
    T = prompt.shape[1]
    if want.numel() > T and torch.equal(want[:T], prompt[0]):
        want = want[T:]                                    # drop the prompt if it was stored too
    got = greedy_generate(prompt, W, CFG, max_new_tokens=want.numel())
    assert got == want.tolist()