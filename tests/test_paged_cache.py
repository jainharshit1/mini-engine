"""Paged KV cache tests: the block pool's bookkeeping, and the engine giving the same answers
when a request's blocks are scattered across the pool. Tiny random model, no download needed."""
import torch
from engine.kv_cache import BlockPool
from engine.llm_engine import LLMEngine
from engine.qwen3 import forward
from engine.sampling_params import SamplingParams
from tiny_model import CFG, make_tiny_weights

W = make_tiny_weights()
GREEDY = SamplingParams(temperature=0, max_tokens=10)


# ---------- the pool's bookkeeping ----------

def test_blocks_are_given_only_as_needed_and_all_come_back():
    pool = BlockPool(CFG, num_blocks=6, max_len_cache=40, block_size=4)
    assert pool.allocate_blocks("A", 5) == [0, 1]              # 5 positions -> 2 blocks of 4
    assert pool.allocate_blocks("A", 8) == []                  # still fits in 2 blocks
    assert pool.allocate_blocks("A", 9) == [2]                 # position 8 needs a 3rd block
    assert pool.allocate_blocks("B", 12) == [3, 4, 5]
    assert pool.block_table_of_req == {"A": [0, 1, 2], "B": [3, 4, 5]}
    assert pool.allocate_blocks("C", 1) is None                # pool empty: nothing changes
    assert "C" not in pool.block_table_of_req and pool.num_free_blocks == 0
    pool.free_blocks("A")
    assert pool.allocate_blocks("C", 6) == [2, 1]              # freed blocks are reused (A's last block first)
    pool.free_blocks("B"); pool.free_blocks("C")
    assert pool.num_free_blocks == 6 and pool.block_table_of_req == {}


# ---------- the engine on top of it ----------

def greedy_without_cache(prompt, max_tokens):
    """Reference answer: recompute the whole sequence every step, no KV cache at all."""
    tokens = list(prompt)
    with torch.inference_mode():
        for _ in range(max_tokens):
            tokens.append(int(forward(torch.tensor([tokens]), W, CFG, logits_to_keep=1)[0, -1].argmax()))
    return tokens[len(prompt):]


def run_to_end(engine):
    outputs = {}
    while engine.has_unfinished_requests():
        for out in engine.step():
            outputs.setdefault(out.request_id, []).append(out.token_id)
    return outputs


def test_scattered_blocks_give_the_same_answer():
    pool = BlockPool(CFG, num_blocks=20, max_len_cache=32, block_size=4)
    # fragment the pool: take every block, then free every other one, so requests get scattered blocks
    for i in range(20):
        pool.allocate_blocks(f"filler{i}", 4)
    for i in range(0, 20, 2):
        pool.free_blocks(f"filler{i}")
    engine = LLMEngine(W, CFG, max_num_seqs=2, max_num_batched_tokens=32, cache=pool)
    prompts = {"A": [1, 2, 3, 4, 5, 6, 7], "B": [8, 9, 10, 11, 12]}
    for request_id, prompt in prompts.items():
        engine.add_request(request_id, prompt, GREEDY)
    outputs = {}
    for out in engine.step():                                   # first step: both prefill
        outputs.setdefault(out.request_id, []).append(out.token_id)
    assert pool.block_table_of_req["A"] == [0, 2]               # prompt 7 -> 2 blocks, every other block:
    assert pool.block_table_of_req["B"] == [4, 6]               # really not side by side
    for request_id, tokens in run_to_end(engine).items():
        outputs[request_id] += tokens
    for request_id, prompt in prompts.items():
        assert outputs[request_id] == greedy_without_cache(prompt, GREEDY.max_tokens), request_id
    for i in range(1, 20, 2):
        pool.free_blocks(f"filler{i}")
    assert pool.num_free_blocks == pool.num_blocks


def test_requests_share_a_small_pool():
    # 6 blocks of 4 positions. Each request may grow to ceil((5 + 10 - 1) / 4) = 4 blocks, so they cannot all
    # grow at once: some wait or get preempted, and every answer must still be the reference answer.
    engine = LLMEngine(W, CFG, max_num_seqs=3, max_num_batched_tokens=32, max_len_cache=24,
                       num_blocks=6, block_size=4)
    prompts = {"A": [1, 2, 3, 4, 5], "B": [6, 7, 8, 9, 10], "C": [11, 12, 13, 14, 15]}
    for request_id, prompt in prompts.items():
        engine.add_request(request_id, prompt, GREEDY)
    outputs = run_to_end(engine)
    for request_id, prompt in prompts.items():
        assert outputs[request_id] == greedy_without_cache(prompt, GREEDY.max_tokens), request_id
    assert engine.cache.num_free_blocks == engine.cache.num_blocks


def test_blocks_are_given_as_the_request_grows():
    engine = LLMEngine(W, CFG, max_num_seqs=2, max_num_batched_tokens=32, max_len_cache=64, block_size=4)
    engine.add_request("A", [1, 2, 3, 4, 5], SamplingParams(temperature=0, max_tokens=12))
    blocks_after_each_step = []
    while engine.has_unfinished_requests():
        engine.step()
        if "A" not in engine.scheduler.running:
            break
        row = engine.batch.req_id_to_row["A"]
        positions_written = int(engine.batch.num_tokens_cached_of_req[row])
        table = engine.cache.block_table_of_req["A"]
        assert len(table) == -(-positions_written // 4)         # exactly ceil(written / 4): nothing reserved ahead
        assert int(engine.batch.num_blocks_of_req[row]) == len(table)
        assert engine.batch.block_table[row, :len(table)].tolist() == table
        blocks_after_each_step.append(len(table))
    # positions written after each step: 5, 6, ..., 15 -> blocks 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4
    assert blocks_after_each_step == [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4]
