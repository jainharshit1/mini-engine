"""Launching the next decode step before this one's tokens are read (LLMEngine, prepare_ahead).
The answers must be exactly those of the engine that waits. Recordings are the stand-ins of test_decode_graph; a token
used before it was read would be UNKNOWN_TOKEN_ID and give a different answer. The last tests need a GPU."""
import random
import pytest
import torch
from engine.decode_graph import DecodeGraphRunner
from engine.input_batch import UNKNOWN_TOKEN_ID
from engine.llm_engine import LLMEngine
from engine.sampling_params import SamplingParams
from tests.test_attention_backends import needs_flashinfer_gpu
from tests.test_decode_graph import gpu_model, use_fake_recordings  # noqa: F401 (fixture)
from tests.tiny_model import CFG, make_tiny_weights

W = make_tiny_weights()


def make_engine(ahead, **settings):
    settings = dict(max_num_seqs=4, max_num_batched_tokens=16, max_len_cache=40, block_size=4,
                    enable_prefix_caching=True) | settings
    engine = LLMEngine(W, CFG, **settings)
    engine.decode_graphs = DecodeGraphRunner(W, CFG, engine.cache, engine.max_num_seqs)
    engine.decode_graphs.record_all_sizes()
    engine.prepare_ahead = ahead
    engine.num_launched_ahead = 0
    launch = engine._launch_step

    def counted_launch(previous=None):
        engine.num_launched_ahead += previous is not None
        return launch(previous)
    engine._launch_step = counted_launch
    return engine


def run_all(engine, requests):
    """requests: [(arrival step, prompt, params)] -> per request (tokens, finish reason)."""
    tokens, reasons, step = {i: [] for i in range(len(requests))}, {}, 0
    while len(reasons) < len(requests):
        for i, (arrival, prompt, params) in enumerate(requests):
            if arrival == step:
                engine.add_request(i, prompt, params)
        for output in engine.step():
            assert output.request_id not in reasons, "a token after the last one"
            tokens[output.request_id].append(output.token_id)
            if output.finished:
                reasons[output.request_id] = output.finish_reason
        step += 1
        assert step < 2000
    return [(tokens[i], reasons[i]) for i in range(len(requests))]


def assert_nothing_left(engine):
    assert not engine.has_unfinished_requests() and engine.launched is None
    assert engine.batch.num_reqs == 0 and not engine.scheduler.requests and not engine.scheduler.running
    assert engine.cache.num_free_blocks == engine.cache.num_blocks and not any(engine.cache.ref_count_of_block)


def random_requests(rng):
    requests = []
    for i in range(rng.randint(1, 9)):
        start = rng.choice([[], [1, 2, 3, 4, 5, 6, 7, 8]])                        # some share a cached prefix
        prompt = start + [rng.randrange(CFG["vocab_size"]) for _ in range(rng.randint(1, 12))]
        sampled = rng.random() < 0.4
        requests.append((rng.randint(0, 12), prompt, SamplingParams(
            temperature=0.9 if sampled else 0, top_k=rng.choice([0, 10]) if sampled else 0, seed=i if sampled else None,
            max_tokens=rng.randint(1, 16), ignore_eos=rng.random() < 0.3,
            stop_token_ids=(rng.randrange(CFG["vocab_size"]),) if rng.random() < 0.3 else ())))
    return requests


@pytest.mark.parametrize("seed", range(40))
def test_same_answers_as_waiting(monkeypatch, seed):
    """Random mixes of end tokens, stop tokens, max_tokens, late arrivals, seeded sampling, shared prefixes and
    small pools (preemption)."""
    use_fake_recordings(monkeypatch)
    rng = random.Random(seed)
    requests = random_requests(rng)
    settings = dict(eos_token_ids=rng.sample(range(CFG["vocab_size"]), 6), num_blocks=rng.choice([None, 12, 20]))
    expected = run_all(make_engine(False, **settings), requests)
    engine = make_engine(True, **settings)
    assert run_all(engine, requests) == expected
    assert_nothing_left(engine)


GREEDY = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True)


def test_the_next_step_is_launched_before_the_tokens_are_read(monkeypatch):
    use_fake_recordings(monkeypatch)
    engine, log = make_engine(True), []
    launch, collect = engine._launch_step, engine._collect_step
    engine._launch_step = lambda previous=None: (log.append("launch"), launch(previous))[1]
    engine._collect_step = lambda launched: (log.append("read"), collect(launched))[1]
    run_all(engine, [(0, [1, 2, 3], SamplingParams(temperature=0, max_tokens=4, ignore_eos=True))])
    assert log == ["launch", "launch", "read", "launch", "read", "launch", "read", "read"]   # 4 steps for 4 tokens


def test_max_tokens_wastes_no_step_and_an_end_token_wastes_one(monkeypatch):
    use_fake_recordings(monkeypatch)
    engine = make_engine(True)
    [(tokens, _)] = run_all(engine, [(0, [1, 2, 3], GREEDY)])
    assert engine.num_launched_ahead == 11
    end_token = next(t for t in tokens if tokens.index(t) >= 2)
    engine = make_engine(True, eos_token_ids=[end_token])
    [(short, reason)] = run_all(engine, [(0, [1, 2, 3], SamplingParams(temperature=0, max_tokens=12))])
    assert reason == "eos" and short == tokens[:tokens.index(end_token) + 1]
    assert engine.num_launched_ahead == len(short)       # the last one was for nothing
    assert_nothing_left(engine)


def test_waits_when_somebody_could_join(monkeypatch):
    use_fake_recordings(monkeypatch)
    engine = make_engine(True, max_num_seqs=2)
    engine.add_request("a", [1, 2, 3], GREEDY)
    engine.step()
    assert engine.launched is not None
    engine.add_request("b", [4, 5], GREEDY)              # there is a free row
    engine.step()
    assert engine.launched is None
    engine.step()                                        # b joins
    assert set(engine.scheduler.running) == {"a", "b"} and engine.launched is not None
    engine.add_request("c", [6], GREEDY)                 # no free row: c cannot join, so nobody waits for it
    engine.step()
    assert engine.launched is not None


@pytest.mark.parametrize("abort_at", range(1, 13))
def test_abort_at_any_moment(monkeypatch, abort_at):
    """The others get the same answers; the aborted one gets no more tokens; its ID can be used again at once."""
    use_fake_recordings(monkeypatch)
    prompts = {"a": [1, 2, 3], "b": [4, 5, 6, 7, 8], "c": [9]}

    def run(ahead):
        engine, tokens = make_engine(ahead), {"a": [], "b": [], "c": [], "a again": []}
        for i, (name, prompt) in enumerate(prompts.items()):
            engine.add_request(name, prompt, SamplingParams(temperature=0, max_tokens=8 + 2 * i, ignore_eos=True))
        name_of_a = "a"
        for step in range(60):
            if step == abort_at:
                engine.abort_request("a")
                engine.add_request("a", [7, 7], SamplingParams(temperature=0, max_tokens=5, ignore_eos=True))
                name_of_a = "a again"
            for output in engine.step():
                tokens[name_of_a if output.request_id == "a" else output.request_id].append(output.token_id)
        assert_nothing_left(engine)
        return tokens
    assert run(True) == run(False)


def test_abort_everybody(monkeypatch):
    use_fake_recordings(monkeypatch)
    engine = make_engine(True)
    for i in range(3):
        engine.add_request(i, [1 + i, 2], GREEDY)
    engine.step(), engine.step()
    for i in range(3):
        engine.abort_request(i)
    assert not engine.has_unfinished_requests() and engine.step() == []
    assert_nothing_left(engine)


@torch.inference_mode()
def test_abort_a_request_whose_last_token_is_on_its_way(monkeypatch):
    use_fake_recordings(monkeypatch)
    engine = make_engine(True)
    engine.add_request("short", [1, 2], SamplingParams(temperature=0, max_tokens=3, ignore_eos=True))
    engine.add_request("long", [3, 4], GREEDY)
    engine.step()                                        # token 1 read, step 2 launched
    engine.step()                                        # token 2 read, step 3 launched: short's last
    engine.launched, launched = None, engine.launched
    following = engine._launch_step(previous=launched)   # short is released now
    assert "short" not in engine.scheduler.running and "short" in engine.scheduler.requests
    engine.abort_request("short")
    assert [output.request_id for output in engine._collect_step(launched)] == ["long"]
    engine.launched = following
    while engine.has_unfinished_requests():
        engine.step()
    assert_nothing_left(engine)


def test_waits_when_somebody_might_be_preempted(monkeypatch):
    use_fake_recordings(monkeypatch)
    engine = make_engine(True, num_blocks=10, max_num_seqs=2)
    for i in range(2):
        engine.add_request(i, [1 + i, 2, 3], SamplingParams(temperature=0, max_tokens=30, ignore_eos=True))
    while engine.scheduler.num_preemptions_total == 0:
        engine.step()
        num_free = engine.cache.num_free_blocks
        if engine.launched is None and engine.batch.num_reqs == 2:
            assert num_free < 2                          # the only reason to wait here
    assert engine.num_launched_ahead > 5


def test_a_released_request_leaves_its_blocks_in_the_prefix_cache(monkeypatch):
    use_fake_recordings(monkeypatch)

    def num_tokens_reused(ahead):
        engine = make_engine(ahead)
        [(tokens, _)] = run_all(engine, [(0, [1, 2, 3], SamplingParams(temperature=0, max_tokens=10, ignore_eos=True))])
        run_all(engine, [(0, [1, 2, 3] + tokens + [5], GREEDY)])
        return engine.cache.num_prompt_tokens_hit
    assert num_tokens_reused(True) == num_tokens_reused(False) == 12      # positions 0 .. 11: 3 full blocks


def test_needs_recorded_steps():
    with pytest.raises(ValueError, match="needs recorded decode steps"):
        LLMEngine(W, CFG, max_len_cache=16, prepare_ahead="on")
    assert not LLMEngine(W, CFG, max_len_cache=16, prepare_ahead="auto").prepare_ahead
    assert UNKNOWN_TOKEN_ID < 0


@needs_flashinfer_gpu
def test_same_tokens_on_a_gpu(gpu_model):
    """Real asynchronous steps. Only max_tokens ends a request, so both engines run the same batch sizes and even
    BF16 rounding must agree."""
    weights, cfg = gpu_model

    def run(prepare_ahead):
        engine = LLMEngine(weights, cfg, max_num_seqs=10, max_num_batched_tokens=512, max_len_cache=200, block_size=16,
                           attention_backend="flashinfer", decode_graph="on", merge_gpu_jobs="on", prepare_ahead=prepare_ahead)
        requests = [(0, [(7 * i + j) % cfg["vocab_size"] for j in range(1 + 5 * i)], SamplingParams(
            temperature=0.8 if i % 3 == 0 else 0, seed=i if i % 3 == 0 else None, max_tokens=20 + 9 * i, ignore_eos=True))
            for i in range(10)]
        return run_all(engine, requests)
    assert run("on") == run("off")


@needs_flashinfer_gpu
@torch.inference_mode()
def test_launching_does_not_wait_for_the_gpu(gpu_model):
    """Keep the GPU busy with something long: a decode step (greedy or sampled) must still be launched at once."""
    weights, cfg = gpu_model
    engine = LLMEngine(weights, cfg, max_num_seqs=4, max_num_batched_tokens=64, max_len_cache=200, block_size=16,
                       attention_backend="flashinfer", decode_graph="on", merge_gpu_jobs="on", prepare_ahead="on")
    for i in range(4):
        engine.add_request(i, [1 + i, 2, 3], SamplingParams(temperature=0.7 * (i % 2), top_k=5 * (i % 2), max_tokens=100, ignore_eos=True))
    for _ in range(5):
        engine.step()
    launched, engine.launched = engine.launched, None
    engine._collect_step(launched)
    first = engine._launch_step()                        # may wait: nothing else is prepared
    matrix = torch.randn(4096, 4096, device="cuda")
    for _ in range(100):
        matrix = matrix @ matrix * 1e-4                  # far longer than launching a step
    long_job_done = torch.cuda.Event()
    long_job_done.record()
    engine.decode_graphs.buffers_of_size[4].inputs_copied.synchronize()
    second = engine._launch_step(previous=first)
    assert not long_job_done.query(), "launching a step waited for the GPU"
    assert len(second.wait_for_token_ids()) == 4 and long_job_done.query()
