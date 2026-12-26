"""Step (b) of the paged KV cache: blocks given as requests grow, preemption (recompute) when the pool
runs out, the admission reserve, and max_tokens=None. Tiny random model, no download needed."""
import pytest
import torch
from engine.kv_cache import BlockPool
from engine.input_batch import InputBatch
from engine.llm_engine import LLMEngine
from engine.request import RequestStatus
from engine.sampling_params import SamplingParams
from engine.scheduler import Scheduler
from tiny_model import CFG, make_tiny_weights

W = make_tiny_weights()
PROMPTS = {"A": [1, 2, 3, 4, 5, 6, 7], "B": [8, 9, 10, 11, 12], "C": [13, 14, 15, 16, 17, 18, 19, 20],
           "D": [21, 22, 23]}
GREEDY = SamplingParams(temperature=0, max_tokens=20)
SEEDED = SamplingParams(temperature=1.0, top_p=0.9, max_tokens=20, seed=11)


def alone(prompt, params):
    """The tokens a request produces with a big pool and nobody else in the engine."""
    engine = LLMEngine(W, CFG, max_num_seqs=1, max_num_batched_tokens=64, max_len_cache=64, block_size=4)
    engine.add_request("x", prompt, params)
    return _collect(engine)["x"]


def _collect(engine, check_each_step=None):
    outputs = {}
    while engine.has_unfinished_requests():
        running_before = list(engine.scheduler.running)
        for out in engine.step():
            outputs.setdefault(out.request_id, []).append(out.token_id)
        if check_each_step:
            check_each_step(engine, running_before)
    return outputs


def check_preemption_rules(engine, running_before):
    """After every step: victims are the newest running requests, they sit at the front of the queue in
    their old order (oldest first), and nobody new was admitted in a step that preempted someone."""
    sched = engine.scheduler
    preempted = [rid for rid in running_before if sched.requests.get(rid) is not None
                 and sched.requests[rid].status == RequestStatus.WAITING]
    if not preempted:
        return
    assert running_before[-len(preempted):] == preempted                       # the newest ones, as a block
    assert [r.request_id for r in list(sched.waiting)[:len(preempted)]] == preempted
    assert set(sched.running) <= set(running_before)                           # no admissions this step
    for rid in preempted:
        assert rid not in engine.cache.block_table_of_req                      # its blocks are back in the pool
        assert rid not in engine.batch.req_id_to_row                           # and its table row too


# ---------- choosing how many requests survive (the cumsum formula) ----------

def scheduler_with_free_blocks(num_free):
    pool = BlockPool(CFG, num_blocks=20, max_len_cache=80, block_size=4)
    pool.allocate_blocks("filler", 4 * (20 - num_free))
    batch = InputBatch(max_reqs=5, max_len_inp=81, max_blocks_per_req=20, block_size=4)
    return Scheduler(pool, batch, max_num_seqs=5, max_num_batched_tokens=64, max_waiting=8, admission_reserve_blocks=0)


@pytest.mark.parametrize("num_new_blocks, num_held, num_free, survivors", [
    ([0, 1, 0, 1, 0], [3, 3, 2, 1, 1], 0, 3),   # B and D need a block: preempt E, then D -> A, B, C run
    ([0, 1, 0, 0, 0], [3, 3, 2, 1, 1], 0, 4),   # only B needs one: preempting E is enough
    ([3, 0, 0, 0], [4, 3, 2, 1], 0, 2),         # A needs 3: D gives 1, C gives 2 -> A, B run
    ([1, 1, 1], [2, 2, 2], 3, 3),               # enough free blocks: nobody is preempted
    ([0, 0, 1], [2, 2, 1], 0, 2),               # the newest one needs the block: it steps aside itself
])
def test_number_of_survivors(num_new_blocks, num_held, num_free, survivors):
    sched = scheduler_with_free_blocks(num_free)
    assert sched._num_requests_that_fit(torch.tensor(num_new_blocks), torch.tensor(num_held)) == survivors


# ---------- preemption must not change anyone's answer ----------

def test_preempted_requests_give_the_same_answers():
    # 8 blocks of 4 positions; every request grows to 6 or 7 blocks, so three of them cannot all fit
    engine = LLMEngine(W, CFG, max_num_seqs=3, max_num_batched_tokens=64, max_len_cache=32,
                       num_blocks=8, block_size=4, admission_reserve_blocks=0)
    params = {"A": GREEDY, "B": SEEDED, "C": GREEDY}
    for request_id in "ABC":
        engine.add_request(request_id, PROMPTS[request_id], params[request_id])
    outputs = _collect(engine, check_preemption_rules)
    assert engine.scheduler.num_preemptions_total > 0                          # the test really preempted
    for request_id in "ABC":
        assert outputs[request_id] == alone(PROMPTS[request_id], params[request_id]), request_id
    assert engine.cache.num_free_blocks == engine.cache.num_blocks
    assert engine.batch.num_reqs == 0


def test_long_request_comes_back_in_chunks():
    # After a preemption A must recompute its prompt (15) + outputs, more than the budget (16):
    # it comes back in chunks over several steps (chunked prefill), and its answer does not change.
    engine = LLMEngine(W, CFG, max_num_seqs=2, max_num_batched_tokens=16, max_len_cache=36,
                       num_blocks=9, block_size=4, admission_reserve_blocks=0)
    engine.add_request("B", [1, 2, 3], GREEDY)
    engine.add_request("A", list(range(4, 19)), GREEDY)
    outputs = _collect(engine, check_preemption_rules)
    assert engine.scheduler.requests == {} and engine.scheduler.num_preemptions_total > 0
    assert outputs["A"] == alone(list(range(4, 19)), GREEDY)
    assert outputs["B"] == alone([1, 2, 3], GREEDY)


# ---------- the admission reserve ----------

@pytest.mark.parametrize("reserve, admitted", [(3, False), (0, True)])
def test_admission_keeps_a_reserve_for_running_requests(reserve, admitted):
    engine = LLMEngine(W, CFG, max_num_seqs=2, max_num_batched_tokens=64, max_len_cache=40,
                       num_blocks=10, block_size=4, admission_reserve_blocks=reserve)
    engine.add_request("A", [1] * 8, GREEDY)                   # 2 blocks; admitted alone (nobody to protect)
    engine.add_request("B", [2] * 21, GREEDY)                  # 6 blocks; 8 free: 6 + 3 > 8 with the reserve
    engine.step()
    assert ("B" in engine.scheduler.running) == admitted


# ---------- max_tokens = None ----------

def test_max_tokens_none_runs_to_max_len_cache():
    engine = LLMEngine(W, CFG, max_num_seqs=2, max_num_batched_tokens=32, max_len_cache=16, block_size=4)
    shared = SamplingParams(temperature=0)                      # max_tokens None, used by two prompts
    engine.add_request("short", [1, 2, 3, 4, 5], shared)       # room: 16 - 5 + 1 = 12
    engine.add_request("long", [6] * 10, shared)               # room: 16 - 10 + 1 = 7
    assert shared.max_tokens is None                            # the caller's object is not changed
    reasons, outputs = {}, {}
    while engine.has_unfinished_requests():
        for out in engine.step():
            outputs.setdefault(out.request_id, []).append(out.token_id)
            if out.finished:
                reasons[out.request_id] = out.finish_reason
    assert {k: len(v) for k, v in outputs.items()} == {"short": 12, "long": 7}
    assert reasons == {"short": "length", "long": "length"}
    with pytest.raises(ValueError):
        engine.add_request("x", [1, 2, 3, 4, 5], SamplingParams(max_tokens=13))   # 12 fit, not 13
    with pytest.raises(ValueError):
        engine.add_request("y", [1] * 17, SamplingParams())                        # prompt alone fills the cache


# ---------- startup checks ----------

def test_startup_checks():
    with pytest.raises(ValueError):
        LLMEngine(W, CFG, max_len_cache=CFG["max_position_embeddings"] + 1)       # past the RoPE table
    with pytest.raises(ValueError):
        LLMEngine(W, CFG, max_len_cache=32, num_blocks=7, block_size=4)           # one request needs 8 blocks
    LLMEngine(W, CFG, max_len_cache=32, num_blocks=8, block_size=4)               # exactly enough: fine
