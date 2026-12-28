"""engine/decode_graph.py: recorded decode steps.
Without a GPU nothing can be recorded, so here a "recording" is a stand-in that runs the same function again when it
is replayed, and attention is slow plain Python that reads only the fixed tensors. That checks everything around the
recording: fixed inputs, padding, which steps are replayed, and that nobody else's K/V is touched.
The last tests make real recordings and need a GPU and FlashInfer."""
import pytest
import torch
import engine.decode_graph as decode_graph
from engine.attention_backends import FlashInferAttentionBackend, TorchAttentionBackend
from engine.decode_graph import DecodeGraphRunner, DecodeInputBuffers, make_decode_graphs, sizes_to_record
from engine.kv_cache import BlockPool
from engine.llm_engine import LLMEngine
from engine.qwen3 import forward_batch, generate_stream
from engine.sampling_params import SamplingParams
from tests.test_attention_backends import needs_flashinfer_gpu, slow_paged_attention
from tests.tiny_model import CFG, make_tiny_weights
import tests.tiny_model as tiny_model

W = make_tiny_weights()
PROMPTS = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [21, 22, 23], [1, 2, 3, 4, 5, 6, 7, 8, 30], [40], [5, 6], [7, 7, 7, 7, 7, 7, 7]]


class FakeRecordedDecode:
    """Same rules as FlashInferRecordedDecode: plan() copies into fixed tensors, run() reads only those."""

    def __init__(self, cfg, cache, num_rows, workspace, max_num_block_ids=None):
        self.num_rows = num_rows
        self.first_block = torch.zeros(num_rows + 1, dtype=torch.int32)
        self.block_ids = torch.zeros(max_num_block_ids or num_rows * cache.max_blocks_per_req, dtype=torch.int32)
        self.len_last_block = torch.zeros(num_rows, dtype=torch.int32)

    def plan(self, buffers):
        assert buffers.first_block_index_of_req.dtype == buffers.block_ids.dtype == torch.int32
        assert len(buffers.block_ids) == buffers.first_block_index_of_req[-1]
        self.first_block.copy_(buffers.first_block_index_of_req)
        self.block_ids[:len(buffers.block_ids)].copy_(buffers.block_ids)
        self.len_last_block.copy_(buffers.len_last_block_of_req)

    def run(self, q, layer, cache, is_last_layer):
        assert q.shape[0] == self.num_rows
        return slow_paged_attention(q, cache.paged_k_v(layer), range(self.num_rows + 1), self.first_block,
                                    self.block_ids, self.len_last_block)


class FakeRecording:
    num_replays = 0

    def __init__(self, compute):
        self.compute, self.logits = compute, compute().clone()

    def replay(self):
        FakeRecording.num_replays += 1
        self.logits.copy_(self.compute())


def use_fake_recordings(monkeypatch):
    def record(self, compute):
        recording = FakeRecording(compute)
        return recording, recording.logits
    monkeypatch.setattr(decode_graph, "FlashInferRecordedDecode", FakeRecordedDecode)
    monkeypatch.setattr(DecodeGraphRunner, "record_jobs", record)
    monkeypatch.setattr(FakeRecording, "num_replays", 0)


def make_engine(with_graphs, **settings):
    settings = dict(max_num_seqs=6, max_num_batched_tokens=16, max_len_cache=32, block_size=4) | settings
    engine = LLMEngine(W, CFG, **settings)
    if with_graphs:
        engine.decode_graphs = DecodeGraphRunner(W, CFG, engine.cache, engine.max_num_seqs)
        engine.decode_graphs.record_all_sizes()
    return engine


def run_all(engine, add_at_step, params=None):
    """add_at_step[i]: the step before which PROMPTS[i] arrives. Returns the tokens of every request."""
    outputs, step = {i: [] for i in range(len(PROMPTS))}, 0
    while engine.has_unfinished_requests() or step <= max(add_at_step):
        for i, arrival in enumerate(add_at_step):
            if arrival == step:
                engine.add_request(i, PROMPTS[i], params[i] if params else SamplingParams(temperature=0, max_tokens=8 + i))
        for output in engine.step():
            outputs[output.request_id].append(output.token_id)
        step += 1
    return outputs


def test_sizes_to_record():
    assert sizes_to_record(64) == [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
    assert sizes_to_record(8) == [1, 2, 4, 8]
    assert sizes_to_record(10) == [1, 2, 4, 8, 10]
    assert (sizes_to_record(1), sizes_to_record(3)) == ([1], [1, 2, 3])


@pytest.mark.parametrize("settings", [
    {},
    {"num_blocks": 14},                                  # too few blocks: requests are preempted and come back
    {"max_num_batched_tokens": 6},                       # prompts in small chunks, mixed with decoding
    {"max_num_seqs": 3},                                 # some have to wait for a row
])
@pytest.mark.parametrize("add_at_step", [[0] * 6, [0, 0, 3, 5, 6, 20]])
def test_same_tokens_as_without_recording(monkeypatch, settings, add_at_step):
    use_fake_recordings(monkeypatch)
    expected = run_all(make_engine(False, **settings), add_at_step)
    assert run_all(make_engine(True, **settings), add_at_step) == expected
    assert FakeRecording.num_replays > 5


def test_seeded_sampling_is_unchanged(monkeypatch):
    use_fake_recordings(monkeypatch)
    params = [SamplingParams(temperature=0.9, top_k=20, top_p=0.95, max_tokens=8, seed=i) for i in range(len(PROMPTS))]
    assert run_all(make_engine(True), [0] * 6, params) == run_all(make_engine(False), [0] * 6, params)


def test_only_pure_decode_steps_are_replayed(monkeypatch):
    use_fake_recordings(monkeypatch)
    engine = make_engine(True)
    engine.add_request("a", PROMPTS[0], SamplingParams(temperature=0, max_tokens=5))
    engine.step()
    assert FakeRecording.num_replays == 0                # prefill
    engine.step()
    assert FakeRecording.num_replays == 1                # decode
    engine.add_request("b", PROMPTS[1], SamplingParams(temperature=0, max_tokens=5))
    engine.step()
    assert FakeRecording.num_replays == 1                # a decodes, b prefills
    engine.step()
    assert FakeRecording.num_replays == 2                # both decode


def test_the_smallest_recording_that_fits_is_used(monkeypatch):
    use_fake_recordings(monkeypatch)
    for num_reqs, size in [(1, 1), (2, 2), (3, 4), (5, 6), (6, 6)]:
        engine, step = decode_step(num_reqs)
        runner = DecodeGraphRunner(W, CFG, engine.cache, max_num_seqs=6)
        with torch.inference_mode():
            runner.record_all_sizes()
            replayed = []
            for s, recording in runner.recording_of_size.items():
                recording.replay = lambda s=s: replayed.append(s)
            runner.run(step)
        assert replayed == [size]


def decode_step(num_reqs):
    """An engine whose next step is a decode of num_reqs requests, and that step."""
    engine = make_engine(False)
    for i in range(num_reqs):
        engine.add_request(i, PROMPTS[i], SamplingParams(temperature=0, max_tokens=8))
    while any(engine.batch.num_tokens[:engine.batch.num_reqs] - engine.batch.num_tokens_cached_of_req[:engine.batch.num_reqs] != 1) \
            or engine.batch.num_reqs < num_reqs:
        engine.step()
    engine.scheduler.schedule()
    return engine, engine.batch.prepare()


@torch.inference_mode()
def test_padding_rows_touch_only_the_padding_block(monkeypatch):
    use_fake_recordings(monkeypatch)
    engine, step = decode_step(num_reqs=5)               # size 6 is the next recorded one: 1 dummy
    cache = engine.cache
    runner = DecodeGraphRunner(W, CFG, cache, max_num_seqs=8)
    k_before = cache.k.clone()
    runner.record_all_sizes()
    changed = (cache.k != k_before).flatten(2).any(-1).any(0).nonzero().flatten().tolist()       # pool rows
    padding_slot = cache.padding_block_id * cache.block_size
    assert changed == [padding_slot]                     # recording itself disturbs nobody
    k_before = cache.k.clone()
    logits = runner.run(step)                            # 5 requests in the size-8 recording: 3 dummies
    changed = (cache.k != k_before).flatten(2).any(-1).any(0).nonzero().flatten().tolist()
    assert set(changed) - {padding_slot} == set(step.cache_slot_of_token.tolist())
    assert logits.shape == (5, CFG["vocab_size"]) and bool(logits.isfinite().all())
    assert torch.allclose(logits, forward_batch(step, W, CFG, cache), atol=1e-4)


def test_padding_block_is_never_given_away():
    cache = BlockPool(CFG, num_blocks=4, max_len_cache=16, block_size=4, dtype=torch.float32, device="cpu")
    assert sorted(cache.allocate_blocks("a", 16)) == [0, 1, 2, 3] and cache.padding_block_id == 4
    assert cache.num_free_blocks == 0 and cache.allocate_blocks("b", 1) is None
    assert cache.k.shape[1] == 5 * 4


def test_inputs_stay_at_the_same_addresses():
    """A recording keeps addresses: new values must go into the same tensors."""
    _, step = decode_step(num_reqs=3)
    buffers = DecodeInputBuffers(4, BlockPool(CFG, 48, 32, 4, torch.float32, device="cpu"))
    names = ("step_inp_tok_ids", "position_of_token", "cache_slot_of_token")
    addresses = [getattr(buffers, name).data_ptr() for name in names]
    buffers.fill(step)
    assert [getattr(buffers, name).data_ptr() for name in names] == addresses
    for name in names:
        assert getattr(buffers, name)[:3].tolist() == getattr(step, name).tolist()
    assert buffers.cache_slot_of_token[3] == 48 * 4 and buffers.block_ids[-1] == 48
    assert buffers.first_block_index_of_req.tolist()[-1] == len(buffers.block_ids) == int(step.num_blocks_of_req.sum()) + 1
    with pytest.raises(AssertionError, match="do not fit"):
        DecodeInputBuffers(2, BlockPool(CFG, 48, 32, 4, torch.float32, device="cpu")).fill(step)


def test_choice_on_the_cpu():
    cache = BlockPool(CFG, num_blocks=4, max_len_cache=16, block_size=4, dtype=torch.float32, device="cpu")
    backend = TorchAttentionBackend(CFG, cache)
    assert make_decode_graphs("auto", W, CFG, cache, backend, 4) is None
    assert make_decode_graphs("off", W, CFG, cache, backend, 4) is None
    with pytest.raises(ValueError, match="needs the flashinfer attention"):
        LLMEngine(W, CFG, max_len_cache=16, decode_graph="on")


def test_generate_stream_makes_the_engine_before_the_first_token(monkeypatch):
    """So the time to the first token does not include the engine's startup (recording takes seconds)."""
    made = []
    original_init = LLMEngine.__init__
    monkeypatch.setattr(LLMEngine, "__init__", lambda self, *a, **k: (made.append(1), original_init(self, *a, **k))[1])
    cache = BlockPool.for_requests(CFG, 1, 32, 4, torch.float32, device="cpu")
    stream = generate_stream([PROMPTS[1]], SamplingParams(temperature=0, max_tokens=3), W, CFG, cache)
    assert made == [1] and len(list(stream)) == 3
    assert list(generate_stream([], SamplingParams(), W, CFG, cache)) == []


@pytest.fixture
def gpu_model(monkeypatch):
    """The tiny model on the GPU, with Qwen3's head_dim (FlashInfer ships that kernel ready-made)."""
    cfg = {**CFG, "head_dim": 128}
    monkeypatch.setattr(tiny_model, "CFG", cfg)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    return {name: w.to("cuda", dtype) for name, w in tiny_model.make_tiny_weights().items()}, cfg


@needs_flashinfer_gpu
@torch.inference_mode()
@pytest.mark.parametrize("merge_gpu_jobs", ["off", "on"])
def test_real_recording_matches_the_normal_step(gpu_model, merge_gpu_jobs):
    """Every step of a changing batch, both ways on the same cache: the recorded logits must equal the normal ones
    (up to BF16 rounding), with and without merged GPU jobs, also when requests get longer than they were when the recording was made."""
    weights, cfg = gpu_model
    engine = LLMEngine(weights, cfg, max_num_seqs=10, max_num_batched_tokens=64, max_len_cache=200, block_size=16,
                       attention_backend="flashinfer", decode_graph="on", merge_gpu_jobs=merge_gpu_jobs)
    assert engine.decode_graphs.sizes == [1, 2, 4, 8, 10]
    normal = FlashInferAttentionBackend(cfg, engine.cache)
    original_run, sizes_seen, worst = engine.decode_graphs.run, set(), 0.0

    def run_both(step):
        nonlocal worst
        expected = forward_batch(step, weights, cfg, engine.cache, normal).float()
        actual = original_run(step).float()
        sizes_seen.add(len(actual))
        worst = max(worst, float((actual - expected).abs().max() / expected.abs().max()))
        return actual
    engine.decode_graphs.run = run_both
    for i in range(10):
        prompt = [(7 * i + j) % cfg["vocab_size"] for j in range(1 + 11 * i)]
        engine.add_request(i, prompt, SamplingParams(temperature=0, max_tokens=20 + 7 * i, ignore_eos=True))
    while engine.has_unfinished_requests():
        engine.step()
    assert sizes_seen == set(range(1, 11))
    assert worst < 0.15, worst            # BF16 rounding alone gives up to 0.05; one token attended wrongly: 0.3
