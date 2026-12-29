"""engine/prefill_graph.py: recorded steps that contain a prefill. Without a GPU the recordings and the attention are the
stand-ins of test_decode_graph.py; the last tests make real recordings and need a GPU and FlashInfer."""
import pytest
import torch
import engine.prefill_graph as prefill_graph
from engine.attention_backends import FLASHINFER_WORKSPACE_BYTES, FlashInferAttentionBackend, flashinfer_workspace_bytes
from engine.decode_graph import DecodeGraphRunner
from engine.llm_engine import LLMEngine
from engine.merged_layer import MergedLayer
from engine.prefill_graph import PrefillGraphRunner, PrefillInputBuffers, make_prefill_graphs, token_sizes_to_record
from engine.qwen3 import forward_batch
from engine.sampling_params import SamplingParams
from tests.test_attention_backends import needs_flashinfer_gpu, slow_paged_attention
from tests.test_decode_graph import (PROMPTS, FakeRecordedDecode, W, gpu_model, make_engine, run_all,  # noqa: F401
                                     use_fake_recordings)
from tests.tiny_model import CFG

GREEDY = SamplingParams(temperature=0, max_tokens=8)


class FakeRecordedPrefill:
    """Same rules as FlashInferRecordedPrefill: plan() copies into fixed tensors, run() reads only those."""

    def __init__(self, cfg, cache, num_tokens, num_rows, max_num_block_ids, workspace):
        self.num_tokens, self.num_rows = num_tokens, num_rows
        self.first_query = torch.zeros(num_rows + 1, dtype=torch.int32)
        self.last_layer = FakeRecordedDecode(cfg, cache, num_rows, workspace, max_num_block_ids)

    def plan(self, buffers):
        assert buffers.first_query_index_of_req.dtype == torch.int32
        assert buffers.first_query_index_of_req[-1] == self.num_tokens
        assert bool((buffers.first_query_index_of_req.diff() >= 0).all()) and len(buffers.len_last_block_of_req) == self.num_rows
        self.first_query.copy_(buffers.first_query_index_of_req)
        self.last_layer.plan(buffers)

    def run(self, q, layer, cache, is_last_layer):
        if is_last_layer:
            return self.last_layer.run(q, layer, cache, is_last_layer)
        assert q.shape[0] == self.num_tokens
        tables = self.last_layer
        return slow_paged_attention(q, cache.paged_k_v(layer), self.first_query, tables.first_block, tables.block_ids,
                                    tables.len_last_block)


@pytest.fixture
def fake_recordings(monkeypatch):
    use_fake_recordings(monkeypatch)
    monkeypatch.setattr(prefill_graph, "FlashInferRecordedPrefill", FakeRecordedPrefill)
    monkeypatch.setattr(prefill_graph, "TOKEN_SIZES_TO_RECORD", (8, 12, 20))


def make_recorded_engine(merged_layer=None, **settings):
    engine = make_engine(True, **settings)
    engine.prefill_graphs = make_prefill_graphs("on", W, CFG, engine.cache, engine.max_num_seqs,
                                                engine.max_num_batched_tokens, engine.decode_graphs, merged_layer)
    engine.sizes_run = []
    for size, recording in engine.prefill_graphs.recording_of_size.items():
        replay = recording.replay
        recording.replay = lambda size=size, replay=replay: (engine.sizes_run.append(size), replay())
    return engine


def next_step(num_decoding, prompts, **settings):
    """An engine whose next step has num_decoding decoding requests and these new prompts, and that step."""
    engine = make_engine(False, **settings)
    for i in range(num_decoding):
        engine.add_request(i, PROMPTS[i], GREEDY)
    while num_decoding and (engine.scheduler.waiting or not engine.batch.num_reqs
                            or max(engine.batch.num_tokens_to_run_of_req[:engine.batch.num_reqs]) > 1):
        engine.step()
    for i, prompt in enumerate(prompts):
        engine.add_request(f"new {i}", prompt, GREEDY)
    engine.scheduler.schedule()
    return engine, engine.batch.prepare()


def test_token_sizes_to_record():
    assert token_sizes_to_record(65, 2048) == list(prefill_graph.TOKEN_SIZES_TO_RECORD)
    assert token_sizes_to_record(65, 300) == [128, 192, 256, 320]        # 320 holds every step already
    assert token_sizes_to_record(9, 64) == [128]
    assert token_sizes_to_record(129, 2048)[0] == 192                    # at least 1 token per row
    assert token_sizes_to_record(1025, 4096) == []


def test_workspace_is_large_enough():
    qwen = {"num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128}
    assert flashinfer_workspace_bytes(qwen, 1024, 65) == FLASHINFER_WORKSPACE_BYTES
    # what its plan asks for with 64-row tiles: 16 heads * (32 + 256) tiles * 64 rows * (128 + 1) numbers * 4 bytes
    assert flashinfer_workspace_bytes(qwen, 1024, 257) >= 16 * (32 + 256) * 64 * 129 * 4


@pytest.mark.parametrize("settings", [
    {},
    {"num_blocks": 14},                                  # preemption: long recomputations
    {"max_num_batched_tokens": 6},                       # prompts in small chunks, mixed with decoding
    {"max_num_seqs": 3},
    {"max_num_batched_tokens": 40},                      # some steps are larger than every recording
    {"enable_prefix_caching": True},                     # prompts that start in the middle
])
@pytest.mark.parametrize("add_at_step", [[0] * 6, [0, 0, 3, 5, 6, 20]])
def test_same_tokens_as_without_recording(fake_recordings, settings, add_at_step):
    expected = run_all(make_engine(False, **settings), add_at_step)
    engine = make_recorded_engine(**settings)
    assert run_all(engine, add_at_step) == expected
    everything_fits_one_large_step = settings.get("max_num_batched_tokens") == 40 and max(add_at_step) == 0
    assert bool(engine.sizes_run) != everything_fits_one_large_step      # 32 tokens at once: job by job


def test_seeded_sampling_is_unchanged(fake_recordings):
    params = [SamplingParams(temperature=0.9, top_k=20, top_p=0.95, max_tokens=8, seed=i) for i in range(len(PROMPTS))]
    assert run_all(make_recorded_engine(), [0] * 6, params) == run_all(make_engine(False), [0] * 6, params)


def test_together_with_preparing_ahead(fake_recordings):
    expected = run_all(make_engine(False), [0, 0, 3, 5, 6, 20])
    engine = make_recorded_engine()
    engine.prepare_ahead = True
    assert run_all(engine, [0, 0, 3, 5, 6, 20]) == expected


def test_together_with_merged_jobs(fake_recordings, monkeypatch):
    import engine.merged_layer as merged_layer
    for name in ("before_attention", "before_attention_last_layer", "after_attention", "final_scores"):
        monkeypatch.setattr(merged_layer, f"_compiled_{name}", getattr(merged_layer, name))
    expected = run_all(make_engine(False), [0, 0, 3, 5, 6, 20])
    engine = make_recorded_engine(MergedLayer(CFG))
    assert run_all(engine, [0, 0, 3, 5, 6, 20]) == expected and engine.sizes_run


@torch.inference_mode()
@pytest.mark.parametrize("num_decoding,prompts,size", [
    (0, [[40]], 8), (0, [PROMPTS[4]], 8), (0, [list(range(1, 9))], 8),   # 8: not a single dummy
    (0, [PROMPTS[2]], 12), (3, [PROMPTS[5]], 12), (2, [list(range(31, 41)), PROMPTS[5]], 20),
    (0, [PROMPTS[5], PROMPTS[1], PROMPTS[4]], 12), (5, [PROMPTS[5]], 12),                # 12: every row and token used
])
def test_same_scores_and_nobody_else_is_touched(fake_recordings, num_decoding, prompts, size):
    engine, step = next_step(num_decoding, prompts, max_num_batched_tokens=20)
    cache = engine.cache
    runner = PrefillGraphRunner(W, CFG, cache, 6, 20, DecodeGraphRunner(W, CFG, cache, 6))
    k_before = cache.k.clone()
    runner.record_all_sizes()
    padding_slot = cache.padding_block_id * cache.block_size
    changed_rows = lambda: set((cache.k != k_before).flatten(2).any(-1).any(0).nonzero().flatten().tolist())
    assert changed_rows() <= {padding_slot}                              # recording disturbs nobody
    k_before = cache.k.clone()
    logits = runner.run(step)
    assert next(s for s in runner.sizes if s >= len(step.step_inp_tok_ids)) == size
    assert changed_rows() - {padding_slot} == set(step.cache_slot_of_token.tolist())
    assert bool(cache.k.isfinite().all()) and bool(cache.v.isfinite().all())
    assert logits.shape == (num_decoding + len(prompts), CFG["vocab_size"])
    assert torch.allclose(logits, forward_batch(step, W, CFG, cache), atol=1e-4)


def test_inputs_stay_at_the_same_addresses():
    engine, step = next_step(2, [PROMPTS[5]])                            # 1 + 1 + 7 tokens
    buffers = PrefillInputBuffers(16, 7, engine.cache)
    names = ("step_inp_tok_ids", "position_of_token", "cache_slot_of_token", "last_token_index_of_req")
    addresses = [getattr(buffers, name).data_ptr() for name in names]
    buffers.fill(step)
    assert [getattr(buffers, name).data_ptr() for name in names] == addresses
    for name in names[:3]:
        assert getattr(buffers, name)[:9].tolist() == getattr(step, name).tolist()
    assert buffers.last_token_index_of_req.tolist() == [0, 1, 8, 0, 0, 0, 15]
    assert buffers.first_query_index_of_req.tolist() == [0, 1, 2, 9, 9, 9, 9, 16]
    padding = engine.cache.padding_block_id
    num_real_blocks = int(step.num_blocks_of_req.sum())
    assert buffers.block_ids[num_real_blocks:].tolist() == [padding] * (3 + 2)      # 3 empty rows; 7 dummies in blocks of 4
    assert buffers.len_last_block_of_req.tolist()[3:] == [1, 1, 1, 3]
    buffers.fill(None)
    assert set(buffers.cache_slot_of_token.tolist()) == {padding * 4}               # nothing of the old step is left
    with pytest.raises(AssertionError, match="do not fit"):
        PrefillInputBuffers(8, 7, engine.cache).fill(step)
    with pytest.raises(AssertionError, match="one is for padding"):
        PrefillInputBuffers(16, 3, engine.cache).fill(step)


def test_choice():
    engine = make_engine(False)
    choose = lambda mode, graphs, seqs=6: make_prefill_graphs(mode, W, CFG, engine.cache, seqs, 16, graphs)
    assert choose("off", object()) is None and choose("auto", None) is None and choose("auto", object(), 2000) is None
    with pytest.raises(ValueError, match="needs recorded decode steps"):
        choose("on", None)
    with pytest.raises(ValueError, match="at most 1023 requests"):
        choose("on", object(), 2000)


LARGE_STEPS = dict(max_num_seqs=16, max_num_batched_tokens=1024, max_len_cache=256, block_size=16, max_waiting=30)
# prompt lengths that arrive together. The tiny model has 256 positions, so several prompts fill the large sizes
PROMPT_LENGTHS_OF_GROUP = [[1], [40, 86], [128], [129], [230], [200, 50, 40], [200, 160], [210, 210], [200, 200, 90],
                           [200, 200, 200], [230, 230, 230], [220, 220, 220, 190], [240, 240, 240, 240], [17, 3], [90]]


def run_large_steps(engine, cfg):
    """Every group joins while earlier requests decode. Returns the number of tokens of every step."""
    request_id, num_tokens_of_step = 0, []

    def step():
        engine.step()
        num_tokens_of_step.append(engine.last_num_scheduled_tokens)
    for lengths in PROMPT_LENGTHS_OF_GROUP:
        for length in lengths:
            prompt = [(7 * request_id + j) % cfg["vocab_size"] for j in range(length)]
            engine.add_request(request_id, prompt, SamplingParams(temperature=0, max_tokens=6 + request_id % 8, ignore_eos=True))
            request_id += 1
        for _ in range(4):
            step()
    while engine.has_unfinished_requests():
        step()
    return num_tokens_of_step


def test_large_steps_reach_every_size():
    """The GPU test below is only worth something if its steps use every recording."""
    engine = LLMEngine(W, CFG, **LARGE_STEPS)
    num_tokens_of_step = run_large_steps(engine, CFG)
    sizes = {next(s for s in prefill_graph.TOKEN_SIZES_TO_RECORD if s >= n) for n in num_tokens_of_step if n > LARGE_STEPS["max_num_seqs"]}
    assert sizes == set(prefill_graph.TOKEN_SIZES_TO_RECORD)


@needs_flashinfer_gpu
@torch.inference_mode()
@pytest.mark.parametrize("merge_gpu_jobs", ["off", "on"])
def test_real_recording_matches_the_normal_step(gpu_model, merge_gpu_jobs):  # noqa: F811
    """Every step with a prefill, both ways on the same cache, with requests coming and going."""
    weights, cfg = gpu_model
    engine = LLMEngine(weights, cfg, **LARGE_STEPS,
                       attention_backend="flashinfer", decode_graph="on", prefill_graph="on", merge_gpu_jobs=merge_gpu_jobs)
    assert engine.prefill_graphs.sizes == list(prefill_graph.TOKEN_SIZES_TO_RECORD)
    normal = FlashInferAttentionBackend(cfg, engine.cache)
    original_run, sizes_seen, worst = engine.prefill_graphs.run, set(), 0.0

    def run_both(step):
        nonlocal worst
        expected = forward_batch(step, weights, cfg, engine.cache, normal).float()
        actual = original_run(step).float()
        assert bool(actual.isfinite().all())
        sizes_seen.add(next(s for s in engine.prefill_graphs.sizes if s >= len(step.step_inp_tok_ids)))
        worst = max(worst, float((actual - expected).abs().max() / expected.abs().max()))
        return actual
    engine.prefill_graphs.run = run_both
    run_large_steps(engine, cfg)
    assert sizes_seen == set(prefill_graph.TOKEN_SIZES_TO_RECORD)
    assert worst < 0.15, worst                           # the limit and its reason: test_decode_graph.py


@needs_flashinfer_gpu
def test_real_recording_for_one_request(gpu_model):  # noqa: F811
    """The smallest engine: 2 rows, and requests one after another through the same recording."""
    weights, cfg = gpu_model
    answers = []
    for prefill_graph_mode in ("off", "on"):
        engine = LLMEngine(weights, cfg, max_num_seqs=1, max_num_batched_tokens=128, max_len_cache=200, block_size=16,
                           attention_backend="flashinfer", decode_graph="on", prefill_graph=prefill_graph_mode)
        for i, length in enumerate((1, 128, 5, 100)):
            engine.add_request(i, [(3 * i + j) % cfg["vocab_size"] for j in range(length)],
                               SamplingParams(temperature=0, max_tokens=1))
        first_tokens = {}
        while engine.has_unfinished_requests():
            first_tokens.update({output.request_id: output.token_id for output in engine.step()})
        answers.append(first_tokens)
    assert len(answers[1]) == 4
    assert sum(answers[0][i] == answers[1][i] for i in range(4)) >= 3        # BF16 rounding may turn a near-tie
