"""Step (c): chunked prefill. A prompt longer than the token budget is fed in pieces over several steps;
decoding requests run every step; answers are the same as without chunks. Tiny random model."""
import pytest
import torch
from engine.llm_engine import LLMEngine
from engine.sampling_params import SamplingParams
from engine.scheduler import Scheduler
from tiny_model import CFG, make_tiny_weights

W = make_tiny_weights()
GREEDY = SamplingParams(temperature=0, max_tokens=8)
SEEDED = SamplingParams(temperature=1.0, top_p=0.9, max_tokens=8, seed=5)
PROMPTS = {"A": list(range(1, 21)), "B": list(range(21, 34)), "C": list(range(34, 43))}   # 20, 13, 9 tokens


def alone(prompt, params):
    """Tokens with a budget big enough to prefill the whole prompt in one step, nobody else running."""
    engine = LLMEngine(W, CFG, max_num_seqs=1, max_num_batched_tokens=64, max_len_cache=64, block_size=4)
    engine.add_request("x", prompt, params)
    return run(engine)[0]["x"]


def run(engine):
    """Step until done. Returns (tokens of each request, the plan of each step, running before each step)."""
    outputs, plans, running_before = {}, [], []
    while engine.has_unfinished_requests():
        running_before.append(list(engine.scheduler.running))
        for out in engine.step():
            outputs.setdefault(out.request_id, []).append(out.token_id)
        plans.append(dict(engine.last_num_tokens_to_run_of_req))
    return outputs, plans, running_before


@pytest.mark.parametrize("num_tokens_left, budget, expected", [
    ([1, 1, 1], 8, [1, 1, 1]),        # all decoding
    ([10, 1, 1], 8, [6, 1, 1]),       # decodes get their 1 first; the prompt gets the other 6
    ([1, 10, 7], 8, [1, 6, 1]),       # two prompts: the older one gets the spare budget first
    ([3, 4, 1], 10, [3, 4, 1]),       # everything fits
])
def test_split_token_budget(num_tokens_left, budget, expected):
    assert Scheduler._split_token_budget(torch.tensor(num_tokens_left), budget).tolist() == expected


def test_long_prompt_runs_in_chunks():
    engine = LLMEngine(W, CFG, max_num_seqs=1, max_num_batched_tokens=4, max_len_cache=32, block_size=4)
    prompt = list(range(1, 11))                                     # 10 tokens, budget 4: no longer rejected
    params = SamplingParams(temperature=0, max_tokens=3)
    engine.add_request("A", prompt, params)
    tokens_per_step, chunk_per_step = [], []
    while engine.has_unfinished_requests():
        outputs = engine.step()
        tokens_per_step.append(len(outputs))
        chunk_per_step.append(engine.last_num_tokens_to_run_of_req["A"])
    assert chunk_per_step == [4, 4, 2, 1, 1]                       # prompt chunks 4, 4, 2, then decoding
    assert tokens_per_step == [0, 0, 1, 1, 1]                      # the first token comes after the last chunk


def test_chunked_answers_match_and_decodes_never_stall():
    engine = LLMEngine(W, CFG, max_num_seqs=3, max_num_batched_tokens=6, max_len_cache=64, block_size=4)
    params = {"A": GREEDY, "B": SEEDED, "C": GREEDY}
    for request_id in "ABC":
        engine.add_request(request_id, PROMPTS[request_id], params[request_id])
    outputs, plans, running_before = run(engine)
    for plan, before in zip(plans, running_before):
        assert sum(plan.values()) <= 6                              # the budget holds in every step
        assert set(before) <= set(plan)                             # every running request ran: nobody stalled
    assert any(n not in (1, len(PROMPTS[rid])) for plan in plans for rid, n in plan.items())   # chunks happened
    for request_id in "ABC":
        assert outputs[request_id] == alone(PROMPTS[request_id], params[request_id]), request_id


def test_chunks_and_preemption_together():
    # small pool AND small budget: requests are chunked, preempted, recomputed in chunks
    engine = LLMEngine(W, CFG, max_num_seqs=3, max_num_batched_tokens=6, max_len_cache=32,
                       num_blocks=8, block_size=4, admission_reserve_blocks=0)
    params = {"A": GREEDY, "B": SEEDED, "C": GREEDY}
    prompts = {"A": PROMPTS["A"][:12], "B": PROMPTS["B"], "C": PROMPTS["C"]}
    for request_id in "ABC":
        engine.add_request(request_id, prompts[request_id], SamplingParams(
            temperature=params[request_id].temperature, top_p=params[request_id].top_p,
            seed=params[request_id].seed, max_tokens=12))
    outputs = run(engine)[0]
    assert engine.scheduler.num_preemptions_total > 0
    for request_id in "ABC":
        p = params[request_id]
        expected = alone(prompts[request_id], SamplingParams(temperature=p.temperature, top_p=p.top_p,
                                                             seed=p.seed, max_tokens=12))
        assert outputs[request_id] == expected, request_id
    assert engine.cache.num_free_blocks == engine.cache.num_blocks
