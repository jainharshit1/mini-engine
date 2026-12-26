"""Prefix caching: requests that start with the same tokens share K/V blocks (hash chain, reference counts,
empty-first-then-LRU free lists). Answers must not change. Tiny random model, block size 4."""
from engine.kv_cache import BlockPool, hash_block
from engine.llm_engine import LLMEngine
from engine.request import Request
from engine.sampling_params import SamplingParams
from tiny_model import CFG, make_tiny_weights

W = make_tiny_weights()
GREEDY = SamplingParams(temperature=0, max_tokens=6)
SEEDED = SamplingParams(temperature=1.0, top_p=0.9, max_tokens=6, seed=3)
SYSTEM = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]                       # 10 shared tokens = 2 full blocks of 4 + 2


def make_engine(**overrides):
    settings = dict(max_num_seqs=3, max_num_batched_tokens=64, max_len_cache=40, block_size=4)
    settings.update(overrides)
    return LLMEngine(W, CFG, **settings)


def run(engine):
    outputs = {}
    while engine.has_unfinished_requests():
        for out in engine.step():
            outputs.setdefault(out.request_id, []).append(out.token_id)
    return outputs


def alone(prompt, params):
    """The answer with prefix caching off and nobody else in the engine."""
    engine = make_engine(max_num_seqs=1, enable_prefix_caching=False)
    engine.add_request("x", prompt, params)
    return run(engine)["x"]


# ---------- the block pool ----------

def test_hash_chain_depends_on_everything_before():
    h0 = hash_block(None, [1, 2, 3, 4])
    assert hash_block(h0, [5, 6, 7, 8]) != hash_block(hash_block(None, [9, 2, 3, 4]), [5, 6, 7, 8])
    req = Request("r", [1, 2, 3, 4, 5, 6, 7, 8, 9], SamplingParams(max_tokens=3))
    assert req.update_block_hashes(4) == [h0, hash_block(h0, [5, 6, 7, 8])]      # full blocks only


def test_empty_blocks_first_then_least_recently_freed_cached_block():
    pool = BlockPool(CFG, num_blocks=5, max_len_cache=20, block_size=4, enable_prefix_caching=True)
    x = Request("X", list(range(1, 11)), SamplingParams(max_tokens=1))          # 10 tokens: 2 full + 1 partial
    y = Request("Y", list(range(20, 26)), SamplingParams(max_tokens=1))         # 6 tokens: 1 full + 1 partial
    for req in (x, y):
        pool.allocate_blocks(req.request_id, req.num_prompt_tokens)
        pool.cache_full_blocks(req.request_id, req.update_block_hashes(4), req.num_prompt_tokens // 4)
    assert pool.block_table_of_req == {"X": [0, 1, 2], "Y": [3, 4]}
    pool.free_blocks("X")                                       # last block first: 2 (empty), 1, 0 (cached)
    pool.free_blocks("Y")                                       # 4 (empty), 3 (cached)
    assert list(pool.empty_free_block_ids) == [2, 4]
    assert list(pool.cached_free_block_ids) == [1, 0, 3]       # least recently freed first
    assert pool.num_free_blocks == 5
    assert pool.allocate_blocks("Z", 12) == [2, 4, 1]          # both empty blocks first, then evict block 1
    assert pool.hash_of_block[1] is None and len(pool.block_id_of_hash) == 2    # block 1 can't be found any more
    assert pool.find_cached_prefix(x.block_hashes, 2) == [0]   # X's block 0 is still cached; the chain ends at 1
    assert pool.find_cached_prefix(y.block_hashes, 1) == [3]


def test_disabled_pool_never_caches():
    pool = BlockPool(CFG, num_blocks=4, max_len_cache=16, block_size=4, enable_prefix_caching=False)
    x = Request("X", list(range(1, 9)), SamplingParams(max_tokens=1))
    pool.allocate_blocks("X", 8)
    pool.cache_full_blocks("X", x.update_block_hashes(4), 2)
    pool.free_blocks("X")
    assert pool.block_id_of_hash == {} and pool.find_cached_prefix(x.block_hashes, 2) == []


# ---------- the engine ----------

def test_second_request_skips_the_shared_prefix():
    engine = make_engine()
    engine.add_request("A", SYSTEM + [11, 12], GREEDY)
    engine.step()                                               # A's prefill caches blocks 0 and 1 (positions 0-7)
    engine.add_request("B", SYSTEM + [21, 22, 23], GREEDY)
    engine.step()
    assert engine.last_num_tokens_to_run_of_req["B"] == 13 - 8  # B prefills only positions 8..12
    a_blocks, b_blocks = engine.cache.block_table_of_req["A"], engine.cache.block_table_of_req["B"]
    assert a_blocks[:2] == b_blocks[:2] and a_blocks[2] != b_blocks[2]          # shared start, own third block
    assert [engine.cache.ref_count_of_block[b] for b in b_blocks[:2]] == [2, 2]
    assert engine.cache.num_prompt_tokens_hit == 8


def test_shared_blocks_stay_in_use_while_someone_uses_them():
    engine = make_engine()
    engine.add_request("A", SYSTEM + [11], SamplingParams(temperature=0, max_tokens=2))
    engine.step()
    engine.add_request("B", SYSTEM + [21], SamplingParams(temperature=0, max_tokens=8))
    shared = None
    while "A" in engine.scheduler.requests:
        engine.step()
        shared = engine.cache.block_table_of_req["B"][:2]
    assert "B" in engine.scheduler.running                      # A finished, B still runs
    assert [engine.cache.ref_count_of_block[b] for b in shared] == [1, 1]
    assert not set(shared) & (set(engine.cache.empty_free_block_ids) | set(engine.cache.cached_free_block_ids))


def test_answers_are_the_same_with_and_without_prefix_caching():
    prompts = {"A": SYSTEM + [11, 12], "B": SYSTEM + [21, 22, 23], "C": SYSTEM[:8] + [31],
               "D": SYSTEM + [11, 12, 13, 14, 15, 16]}          # D extends A's prompt past a block boundary
    params = {"A": GREEDY, "B": SEEDED, "C": GREEDY, "D": SEEDED}
    engine = make_engine(max_num_seqs=2)
    outputs = {}
    for request_id in "ABCD":                                    # staggered: later ones find earlier blocks
        engine.add_request(request_id, prompts[request_id], params[request_id])
        for out in engine.step():
            outputs.setdefault(out.request_id, []).append(out.token_id)
    for request_id, tokens in run(engine).items():
        outputs.setdefault(request_id, []).extend(tokens)
    assert engine.cache.num_prompt_tokens_hit > 0               # sharing really happened
    for request_id in "ABCD":
        assert outputs[request_id] == alone(prompts[request_id], params[request_id]), request_id
    assert engine.cache.num_free_blocks == engine.cache.num_blocks


def test_fully_cached_prompt_still_computes_its_last_block():
    prompt = SYSTEM[:8]                                         # exactly 2 blocks
    engine = make_engine()
    engine.add_request("A", prompt, GREEDY)
    run(engine)
    engine.add_request("B", prompt, GREEDY)                     # everything is cached now
    engine.step()
    assert engine.last_num_tokens_to_run_of_req["B"] == 4       # block 0 reused, block 1 (positions 4-7) recomputed
    assert engine.cache.num_prompt_tokens_hit == 4              # at most L - 1 = 7 tokens, in whole blocks: 4


def test_fully_cached_prompt_gives_the_same_answer():
    prompt = SYSTEM[:8]
    engine = make_engine()
    engine.add_request("A", prompt, GREEDY)
    first = run(engine)["A"]
    engine.add_request("B", prompt, GREEDY)
    assert run(engine)["B"] == first == alone(prompt, GREEDY)


def test_cache_salt_separates_tenants():
    engine = make_engine()
    engine.add_request("acme-1", SYSTEM + [11], GREEDY, cache_salt="acme")
    first = run(engine)["acme-1"]
    engine.add_request("globex-1", SYSTEM + [11], GREEDY, cache_salt="globex")   # same prompt, other tenant
    other_tenant = run(engine)["globex-1"]
    assert engine.cache.num_prompt_tokens_hit == 0              # no sharing between different salts
    engine.add_request("acme-2", SYSTEM + [11], GREEDY, cache_salt="acme")       # same tenant again
    same_tenant = run(engine)["acme-2"]
    assert engine.cache.num_prompt_tokens_hit == 8              # 2 full blocks reused (11 tokens, at most 10)
    assert first == other_tenant == same_tenant == alone(SYSTEM + [11], GREEDY)   # answers never change


def test_salt_changes_every_hash_of_the_chain():
    plain = Request("a", list(range(1, 13)), SamplingParams(max_tokens=1))
    salted = Request("b", list(range(1, 13)), SamplingParams(max_tokens=1), cache_salt="acme")
    plain_hashes, salted_hashes = plain.update_block_hashes(4), salted.update_block_hashes(4)
    assert len(plain_hashes) == len(salted_hashes) == 3
    assert all(p != s for p, s in zip(plain_hashes, salted_hashes))   # salted once at block 0, differs everywhere


def test_preempted_request_comes_back_through_its_cached_blocks():
    params = SamplingParams(temperature=0, max_tokens=12)
    engine = make_engine(max_num_seqs=3, max_len_cache=24, num_blocks=8, admission_reserve_blocks=0)
    prompts = {"A": [1, 2, 3, 4, 5, 6, 7], "B": [8, 9, 10, 11, 12], "C": [13, 14, 15, 16, 17, 18, 19, 20]}
    for request_id, prompt in prompts.items():
        engine.add_request(request_id, prompt, params)
    outputs = run(engine)
    assert engine.scheduler.num_preemptions_total > 0
    assert engine.cache.num_prompt_tokens_hit > 0               # a returning request found its old blocks
    for request_id, prompt in prompts.items():
        assert outputs[request_id] == alone(prompt, params), request_id
