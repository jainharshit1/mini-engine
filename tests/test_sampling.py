"""Sampling tests. They need no model download: the engine ones use a tiny random Qwen3-shaped model."""
import pytest
import torch
from engine.sampling_params import SamplingParams
from engine.sampler import sample, apply_top_k_top_p
from engine.qwen3 import generate_stream, greedy_stream_batch
from engine.kv_cache import BlockPool
from tiny_model import CFG, make_tiny_weights


# ---------- SamplingParams: bad user input is rejected ----------

@pytest.mark.parametrize("bad", [dict(temperature=-0.1), dict(temperature=float("nan")),
                                 dict(top_p=0.0), dict(top_p=1.5), dict(top_k=-1), dict(top_k=2.5),
                                 dict(max_tokens=0), dict(seed="7"), dict(stop_token_ids=[-3])])
def test_sampling_params_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)


def test_sampling_params_defaults():
    p = SamplingParams()
    assert (p.temperature, p.top_p, p.top_k, p.max_tokens, p.seed) == (1.0, 1.0, 0, None, None)
    assert SamplingParams(temperature=0).is_greedy and not p.is_greedy


# ---------- the sampler on hand-made scores ----------

def columns(R, temperature=1.0, top_k=0, top_p=1.0, seeds=None):
    """Sampling columns for R requests, as the InputBatch would hold them."""
    seeds = seeds or [None] * R
    return (torch.full((R,), float(temperature)), torch.full((R,), top_k, dtype=torch.long),
            torch.full((R,), float(top_p)), [None if s is None else torch.Generator().manual_seed(s) for s in seeds])


def test_temperature_zero_is_argmax():
    logits = torch.randn(5, 50)
    t, k, p, g = columns(5, temperature=0.0)
    assert torch.equal(sample(logits, t, k, p, g), logits.argmax(-1))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_16_bit_scores_are_converted_exactly(dtype):
    """Same tokens as from the same scores in 32 bits, for greedy and for random rows."""
    logits = torch.randn(6, 5000).to(dtype)
    seeds = [1, 2, 3, 4, 5, 6]
    assert torch.equal(sample(logits, *columns(6, temperature=0.0)), logits.argmax(-1))
    assert torch.equal(sample(logits, *columns(6, temperature=0.8, top_k=50, top_p=0.9, seeds=seeds)),
                       sample(logits.float(), *columns(6, temperature=0.8, top_k=50, top_p=0.9, seeds=seeds)))


def test_top_k_1_and_tiny_top_p_are_argmax():
    logits = torch.randn(4, 50)
    assert torch.equal(sample(logits, *columns(4, top_k=1)), logits.argmax(-1))
    assert torch.equal(sample(logits, *columns(4, top_p=1e-6)), logits.argmax(-1))


def test_top_p_keeps_smallest_set_reaching_p():
    logits = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).log()
    kept = apply_top_k_top_p(logits, torch.tensor([0]), torch.tensor([0.75])).isfinite()
    assert kept.tolist() == [[True, True, False, False]]          # 0.5 + 0.3 = 0.8 >= 0.75


def test_top_k_keeps_k_best():
    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0, 0.0]])
    kept = apply_top_k_top_p(logits, torch.tensor([2]), torch.tensor([1.0])).isfinite()
    assert kept.tolist() == [[False, True, False, True, False]]


def test_samples_follow_the_probabilities():
    probs = torch.tensor([0.7, 0.2, 0.1])
    R = 20000                                                     # 20,000 independent draws at once
    ids = sample(probs.log().expand(R, 3).clone(), *columns(R))
    freq = torch.bincount(ids, minlength=3).float() / R
    assert torch.allclose(freq, probs, atol=0.02)


def test_same_seed_same_tokens_different_seed_differs():
    logits = torch.randn(1, 1000)
    a = [sample(logits, t, k, p, g).item() for t, k, p, g in [columns(1, seeds=[3])] for _ in range(20)]
    b = [sample(logits, t, k, p, g).item() for t, k, p, g in [columns(1, seeds=[3])] for _ in range(20)]
    c = [sample(logits, t, k, p, g).item() for t, k, p, g in [columns(1, seeds=[4])] for _ in range(20)]
    assert a == b and a != c


def test_mixed_batch_greedy_rows_stay_greedy():
    logits = torch.randn(4, 50)
    temperature = torch.tensor([0.0, 1.0, 0.0, 1.0])
    out = sample(logits, temperature, torch.zeros(4, dtype=torch.long), torch.ones(4), [None] * 4)
    assert out[0] == logits[0].argmax() and out[2] == logits[2].argmax()


# ---------- the engine with a tiny random model ----------

W = make_tiny_weights()
PROMPTS = [[1, 2, 3, 4, 5], [7, 8], [10, 11, 12, 13, 14, 15, 16], [3]]


def run(prompts, params, eos_ids=()):
    cache = BlockPool.for_requests(CFG, num_requests=len(prompts), max_len_cache=64)
    outputs = [[] for _ in prompts]
    for i, token_id in generate_stream(prompts, params, W, CFG, cache, eos_ids):
        outputs[i].append(token_id)
    assert cache.num_free_blocks == cache.num_blocks              # every block given back
    return outputs


def test_temperature_zero_matches_old_greedy_path():
    cache = BlockPool.for_requests(CFG, num_requests=4, max_len_cache=64)
    greedy = [[] for _ in PROMPTS]
    for i, t in greedy_stream_batch(PROMPTS, W, CFG, cache, 10):
        greedy[i].append(t)
    assert run(PROMPTS, SamplingParams(temperature=0, max_tokens=10)) == greedy


def test_seeded_request_same_alone_and_in_a_batch():
    seeded = SamplingParams(temperature=1.0, top_p=0.9, max_tokens=12, seed=123)
    alone = run(PROMPTS[:1], seeded)[0]
    others = [SamplingParams(temperature=0.8, max_tokens=5), SamplingParams(temperature=0, max_tokens=9),
              SamplingParams(temperature=1.2, top_k=5, max_tokens=12)]
    in_batch = run(PROMPTS, [seeded] + others)[0]
    assert alone == in_batch                                      # other requests do not change its randomness


def test_per_request_max_tokens_and_stop_ids():
    out = run(PROMPTS[:2], [SamplingParams(temperature=0, max_tokens=3), SamplingParams(temperature=0, max_tokens=7)])
    assert [len(o) for o in out] == [3, 7]
    first = out[1][0]
    stopped = run(PROMPTS[1:2], SamplingParams(temperature=0, max_tokens=7, stop_token_ids=[first]))[0]
    assert stopped == [first]                                     # stop token is returned, then the request ends


def test_ignore_eos_keeps_going():
    eos = run(PROMPTS[:1], SamplingParams(temperature=0, max_tokens=8))[0][2]   # pretend the 3rd token is EOS
    assert len(run(PROMPTS[:1], SamplingParams(temperature=0, max_tokens=8), eos_ids={eos})[0]) <= 3
    assert len(run(PROMPTS[:1], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True), eos_ids={eos})[0]) == 8
