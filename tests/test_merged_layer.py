"""engine/merged_layer.py: a layer whose small operations are joined by PyTorch's compiler must compute the same thing.
On a CPU the compiler needs g++ (missing on most Windows machines: skipped there) and takes about 20 seconds once."""
import shutil
import threading
import pytest
import torch
from torch._dynamo.eval_frame import _debug_get_cache_entry_list
import engine.merged_layer as merged_layer
from engine.decode_graph import DecodeGraphRunner
from engine.llm_engine import LLMEngine
from engine.merged_layer import MergedLayer, make_merged_layer
from engine.qwen3 import forward_batch
from engine.sampling_params import SamplingParams
from tests.test_attention_backends import needs_flashinfer_gpu
from tests.test_decode_graph import (PROMPTS, decode_step, gpu_model, make_engine, run_all,  # noqa: F401 (fixture)
                                     use_fake_recordings)
from tests.tiny_model import CFG, make_tiny_weights

W = make_tiny_weights()
FUNCTIONS = ("before_attention", "before_attention_last_layer", "after_attention", "final_scores")
needs_compiler = pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler (only on a CPU)")


def test_choice_by_device():
    cpu, gpu = torch.device("cpu"), torch.device("cuda")
    assert make_merged_layer("auto", CFG, cpu) is None and make_merged_layer("off", CFG, gpu) is None
    assert isinstance(make_merged_layer("auto", CFG, gpu), MergedLayer)
    assert isinstance(make_merged_layer("on", CFG, cpu), MergedLayer)


@torch.inference_mode()
def test_same_logits_and_cache_without_the_compiler(monkeypatch):
    """The functions as ordinary PyTorch: checks our code alone, on every machine."""
    for name in FUNCTIONS:
        monkeypatch.setattr(merged_layer, f"_compiled_{name}", getattr(merged_layer, name))
    prefill = make_engine(False, max_num_batched_tokens=64)
    for i, prompt in enumerate(PROMPTS):
        prefill.add_request(i, prompt, SamplingParams(temperature=0, max_tokens=4))
    prefill.scheduler.schedule()
    steps = [(prefill, prefill.batch.prepare()), decode_step(num_reqs=5)]            # one prefill step, one decode step
    for engine, step in steps:
        expected = forward_batch(step, W, CFG, engine.cache)
        k, v = engine.cache.k.clone(), engine.cache.v.clone()
        engine.cache.k[:, step.cache_slot_of_token] = 0                              # must be written again
        actual = forward_batch(step, W, CFG, engine.cache, merged_layer=MergedLayer(CFG))
        assert torch.allclose(actual, expected, atol=1e-4)
        assert torch.allclose(engine.cache.k, k, atol=1e-5) and torch.allclose(engine.cache.v, v, atol=1e-5)


@needs_compiler
@pytest.mark.parametrize("settings", [{}, {"num_blocks": 14}, {"max_num_batched_tokens": 6}])
def test_same_tokens_when_compiled(settings):
    add_at_step = [0, 0, 3, 5, 6, 20]
    expected = run_all(make_engine(False, **settings), add_at_step)
    assert run_all(make_engine(False, merge_gpu_jobs="on", **settings), add_at_step) == expected


@needs_compiler
def test_same_tokens_when_compiled_and_recorded(monkeypatch):
    use_fake_recordings(monkeypatch)
    expected = run_all(make_engine(False), [0, 0, 3, 5, 6, 20])
    engine = make_engine(False, merge_gpu_jobs="on")
    engine.decode_graphs = DecodeGraphRunner(W, CFG, engine.cache, engine.max_num_seqs, engine.merged_layer)
    engine.decode_graphs.record_all_sizes()
    assert run_all(engine, [0, 0, 3, 5, 6, 20]) == expected


@needs_compiler
def test_nothing_is_compiled_after_startup():
    """A compilation in the middle of traffic would stop every user for seconds. The steps run on another thread
    than the startup, as in the server."""
    torch.compiler.reset()                                  # forget what the other tests compiled
    engine = make_engine(False, merge_gpu_jobs="on", max_num_batched_tokens=64)
    versions = lambda: [len(_debug_get_cache_entry_list(getattr(merged_layer, name).__code__)) for name in FUNCTIONS]
    at_startup = versions()
    assert min(at_startup) >= 2

    def traffic():
        for add_at_step in ([0, 0, 3, 5, 6, 20], [0, 1, 2, 3, 4, 5], [0] * 6):
            run_all(engine, add_at_step)
    thread = threading.Thread(target=traffic)
    thread.start()
    thread.join()
    assert not engine.has_unfinished_requests() and versions() == at_startup


@needs_flashinfer_gpu
@torch.inference_mode()
def test_merged_prefill_matches_the_normal_step_on_a_gpu(gpu_model):
    weights, cfg = gpu_model
    engine = LLMEngine(weights, cfg, max_num_seqs=6, max_num_batched_tokens=256, max_len_cache=200, block_size=16,
                       attention_backend="flashinfer", decode_graph="off", merge_gpu_jobs="on")
    for i in range(6):
        engine.add_request(i, [(7 * i + j) % cfg["vocab_size"] for j in range(1 + 11 * i)], SamplingParams(temperature=0, max_tokens=4))
    engine.scheduler.schedule()
    step = engine.batch.prepare()
    expected = forward_batch(step, weights, cfg, engine.cache, engine.attention_backend).float()
    actual = forward_batch(step, weights, cfg, engine.cache, engine.attention_backend, engine.merged_layer).float()
    assert actual.shape == (6, cfg["vocab_size"])
    assert float((actual - expected).abs().max() / expected.abs().max()) < 0.15      # BF16 rounding: up to 0.05
