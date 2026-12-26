"""Scheduler and LLMEngine tests on the tiny random model (no download needed)."""
import pytest
from engine.llm_engine import LLMEngine
from engine.scheduler import QueueFullError
from engine.sampling_params import SamplingParams
from tiny_model import CFG, make_tiny_weights

W = make_tiny_weights()
PROMPTS = {"A": [1, 2, 3, 4, 5, 6, 7], "B": [8, 9, 10, 11, 12], "C": [13, 14, 15, 16, 17, 18, 19, 20],
           "D": [21, 22], "E": [23, 24, 25]}
GREEDY = SamplingParams(temperature=0, max_tokens=10)
SEEDED = SamplingParams(temperature=1.0, top_p=0.9, max_tokens=10, seed=7)


def make_engine(**overrides):
    settings = dict(max_num_seqs=3, max_num_batched_tokens=64, max_len_cache=64)
    settings.update(overrides)
    return LLMEngine(W, CFG, **settings)


def run_to_end(engine, outputs=None, steps=None):
    """Step until nothing is left. outputs: request_id -> list of tokens. steps: list to log each step."""
    outputs = {} if outputs is None else outputs
    while engine.has_unfinished_requests():
        for out in engine.step():
            outputs.setdefault(out.request_id, []).append(out.token_id)
        if steps is not None:
            steps.append((engine.last_num_scheduled_tokens, engine.batch.num_reqs))
    return outputs


def alone(request_id, params):
    """The tokens a request produces when it is the only one in the engine."""
    engine = make_engine()
    engine.add_request(request_id, PROMPTS[request_id], params)
    return run_to_end(engine)[request_id]


# 1. continuous batching must not change anyone's output

def test_staggered_arrivals_match_running_alone():
    params = {"A": GREEDY, "B": SEEDED, "C": GREEDY}
    engine = make_engine()
    outputs = {}
    engine.add_request("A", PROMPTS["A"], params["A"])
    for _ in range(2):
        for out in engine.step():
            outputs.setdefault(out.request_id, []).append(out.token_id)
    engine.add_request("B", PROMPTS["B"], params["B"])          # joins while A is decoding
    for _ in range(3):
        for out in engine.step():
            outputs.setdefault(out.request_id, []).append(out.token_id)
    engine.add_request("C", PROMPTS["C"], params["C"])          # joins while A and B are decoding
    run_to_end(engine, outputs)
    for request_id in "ABC":
        assert outputs[request_id] == alone(request_id, params[request_id]), request_id
    assert engine.cache.num_free_blocks == engine.cache.num_blocks


# 2. more requests than slots: the rest wait, then run

def test_more_requests_than_slots_wait_their_turn():
    engine = make_engine(max_num_seqs=2)
    for request_id in "ABCDE":
        engine.add_request(request_id, PROMPTS[request_id], GREEDY)
    steps = []
    outputs = run_to_end(engine, steps=steps)
    assert max(num_running for _, num_running in steps) <= 2
    assert sorted(outputs) == list("ABCDE")
    for request_id in "ABCDE":
        assert outputs[request_id] == alone(request_id, GREEDY), request_id
    assert engine.cache.num_free_blocks == engine.cache.num_blocks


# 3. the token budget holds in every step

def test_token_budget_is_never_exceeded():
    engine = make_engine(max_num_seqs=3, max_num_batched_tokens=13)
    for request_id in "ABC":                                    # prompts of 7, 5, 8 tokens
        engine.add_request(request_id, PROMPTS[request_id], GREEDY)
    first = engine.step()
    assert engine.last_num_tokens_to_run_of_req == {"A": 7, "B": 5, "C": 1}   # C starts with a 1-token chunk
    assert engine.last_num_scheduled_tokens == 13
    assert {out.request_id for out in first} == {"A", "B"}     # C is mid-prompt: no token yet
    assert not engine.scheduler.waiting
    steps = [(engine.last_num_scheduled_tokens, engine.batch.num_reqs)]
    outputs = run_to_end(engine, {o.request_id: [o.token_id] for o in first}, steps)
    assert all(num_tokens <= 13 for num_tokens, _ in steps)
    assert outputs["C"] == alone("C", GREEDY)                   # C ran later, same answer


# 4. every way of finishing frees everything

def test_finish_reasons():
    greedy_tokens = alone("A", SamplingParams(temperature=0, max_tokens=8))
    eos_token, stop_token = greedy_tokens[2], greedy_tokens[1]
    engine = LLMEngine(W, CFG, eos_token_ids=[eos_token], max_num_seqs=3, max_num_batched_tokens=64, max_len_cache=64)
    engine.add_request("len", PROMPTS["A"], SamplingParams(temperature=0, max_tokens=1))
    engine.add_request("eos", PROMPTS["A"], SamplingParams(temperature=0, max_tokens=8))
    engine.add_request("stop", PROMPTS["A"], SamplingParams(temperature=0, max_tokens=8, stop_token_ids=[stop_token]))
    reasons = {}
    while engine.has_unfinished_requests():
        for out in engine.step():
            if out.finished:
                reasons[out.request_id] = out.finish_reason
    assert reasons == {"len": "length", "eos": "eos", "stop": "stop"}
    assert engine.cache.num_free_blocks == engine.cache.num_blocks


def test_abort_waiting_and_running():
    engine = make_engine(max_num_seqs=1)
    engine.add_request("A", PROMPTS["A"], GREEDY)
    engine.add_request("B", PROMPTS["B"], GREEDY)
    engine.step()                                               # A running, B waiting (1 table row)
    engine.abort_request("B")                                   # waiting -> removed
    engine.abort_request("A")                                   # running -> blocks and row freed
    engine.abort_request("A")                                   # already gone: no error
    assert not engine.has_unfinished_requests()
    assert engine.cache.num_free_blocks == engine.cache.num_blocks and engine.batch.num_reqs == 0
    engine.add_request("C", PROMPTS["C"], GREEDY)               # the engine still works afterwards
    assert run_to_end(engine)["C"] == alone("C", GREEDY)


# 5. bad input is rejected before it reaches the queue

def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        make_engine(max_num_seqs=4, max_num_batched_tokens=3)  # budget smaller than the number of requests
    engine = make_engine(max_num_seqs=2, max_num_batched_tokens=10, max_len_cache=16, max_waiting=2)
    with pytest.raises(ValueError):
        engine.add_request("x", [], GREEDY)                    # empty prompt
    with pytest.raises(ValueError):
        engine.add_request("x", [1] * 10, GREEDY)              # 10 + 10 > 17: longer than max_len_cache
    with pytest.raises(ValueError):
        engine.add_request("x", [1, 2], "not params")
    engine.add_request("a", [1, 2], SamplingParams(max_tokens=2))
    with pytest.raises(ValueError):
        engine.add_request("a", [1, 2], SamplingParams(max_tokens=2))     # duplicate id
    engine.add_request("b", [1, 2], SamplingParams(max_tokens=2))
    with pytest.raises(QueueFullError):
        engine.add_request("c", [1, 2], SamplingParams(max_tokens=2))     # max_waiting = 2
