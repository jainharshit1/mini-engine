import torch
from engine.input_batch import InputBatch
from engine.sampling_params import SamplingParams

def make_batch(max_reqs, max_len_inp, max_blocks_per_req=4, block_size=4):
    return InputBatch(max_reqs=max_reqs, max_len_inp=max_len_inp,
                      max_blocks_per_req=max_blocks_per_req, block_size=block_size)


def test_prepare_mixes_prefill_and_decode_and_join():
    b = make_batch(max_reqs=3, max_len_inp=16)                   # blocks of 4 positions
    b.add(req_id="a", token_ids=[1, 2, 3], block_ids=[5, 2], params=SamplingParams(max_tokens=4))
    b.add(req_id="b", token_ids=[7, 8], block_ids=[0, 3], params=SamplingParams(max_tokens=4))
    step = b.prepare()
    assert step.step_inp_tok_ids.tolist() == [1, 2, 3, 7, 8]
    assert step.position_of_token.tolist() == [0, 1, 2, 0, 1]
    # a: positions 0..2 in block 5 -> pool rows 20, 21, 22; b: positions 0..1 in block 0 -> rows 0, 1
    assert step.cache_slot_of_token.tolist() == [20, 21, 22, 0, 1]
    assert [s.tolist() for s in step.cache_slots_of_req] == [[20, 21, 22], [0, 1]]
    assert step.num_tokens_cached_of_req == [0, 0] and step.num_new_tokens_of_req == [3, 2]
    assert step.last_token_index_of_req.tolist() == [2, 4]
    b.append_tokens(torch.tensor([4, 9]))
    b.add(req_id="c", token_ids=[20, 21], block_ids=[1], params=SamplingParams(max_tokens=2))
    step = b.prepare()
    assert step.step_inp_tok_ids.tolist() == [4, 9, 20, 21]
    assert step.position_of_token.tolist() == [3, 2, 0, 1]
    # a's position 3 is still in block 5 (row 23); b's position 2 in block 0 (row 2); c in block 1 (rows 4, 5)
    assert step.cache_slot_of_token.tolist() == [23, 2, 4, 5]
    assert [s.tolist() for s in step.cache_slots_of_req] == [[20, 21, 22, 23], [0, 1, 2], [4, 5]]
    assert step.num_tokens_cached_of_req == [3, 2, 0] and step.num_new_tokens_of_req == [1, 1, 2]
    assert step.last_token_index_of_req.tolist() == [0, 1, 3]

def test_prepare_runs_a_prompt_in_chunks():
    b = InputBatch(max_reqs=2, max_len_inp=32, max_blocks_per_req=4, block_size=4)
    b.add(req_id="A", token_ids=list(range(100, 110)), block_ids=[3, 0, 2], params=SamplingParams(max_tokens=5),
          num_tokens_to_run=4)                                  # 10-token prompt, first chunk of 4
    step = b.prepare()
    assert step.position_of_token.tolist() == [0, 1, 2, 3]
    assert step.step_inp_tok_ids.tolist() == [100, 101, 102, 103]
    assert step.samples_token_of_req.tolist() == [False]        # more of the prompt to come: no token
    b.append_tokens(torch.tensor([999]), step.samples_token_of_req)
    assert (int(b.num_tokens_cached_of_req[0]), int(b.num_tokens[0])) == (4, 10)   # c += 4, nothing appended
    assert int(b.num_tokens_to_run_of_req[0]) == 6              # default next plan: the rest
    b.num_tokens_to_run_of_req[0] = 4                           # the scheduler gives the second chunk
    step = b.prepare()
    assert step.position_of_token.tolist() == [4, 5, 6, 7]     # c + offset
    assert step.cache_slot_of_token.tolist() == [0, 1, 2, 3]   # positions 4..7 live in block 0 (its 2nd block)
    assert len(step.cache_slots_of_req[0]) == 8                # attends to positions 0..7
    b.append_tokens(torch.tensor([999]), step.samples_token_of_req)
    step = b.prepare()                                          # last chunk: positions 8, 9
    assert step.position_of_token.tolist() == [8, 9] and step.samples_token_of_req.tolist() == [True]
    b.append_tokens(torch.tensor([7]), step.samples_token_of_req)
    assert (int(b.num_tokens_cached_of_req[0]), int(b.num_tokens[0]), int(b.token_ids[0, 10])) == (10, 11, 7)


def test_condense_moves_last_rows_into_holes():
    b = make_batch(max_reqs=6, max_len_inp=8)
    for i, name in enumerate("ABCDEF"):
        b.add(req_id=name, token_ids=[i + 1] * (i + 1), block_ids=[i], params=SamplingParams(max_tokens=2))
    b.remove("B"); b.remove("D")
    b.condense()
    assert b.num_reqs == 4
    assert b.req_ids[:4] == ["A", "F", "C", "E"]
    assert b.req_id_to_row == {"A": 0, "F": 1, "C": 2, "E": 3}
    assert b.num_tokens[1].item() == 6 and b.block_table[1, 0].item() == 5
    assert b.token_ids[1, :6].tolist() == [6] * 6

def test_condense_no_moves_when_last_rows_finish():
    b = make_batch(max_reqs=4, max_len_inp=8)
    for name in "ABCD":
        b.add(req_id=name, token_ids=[1], block_ids=[0], params=SamplingParams(max_tokens=1))
    b.remove("C"); b.remove("D")
    b.condense()
    assert b.num_reqs == 2 and b.req_ids[:2] == ["A", "B"]

def test_condense_first_and_last_finish():
    b = make_batch(max_reqs=4, max_len_inp=8)
    for name in "ABCD":
        b.add(req_id=name, token_ids=[1], block_ids=[0], params=SamplingParams(max_tokens=1))
    b.remove("A"); b.remove("D")
    b.condense()
    assert b.num_reqs == 2 and b.req_ids[:2] == ["C", "B"]
    assert b.req_id_to_row == {"C": 0, "B": 1}


def test_condense_moves_sampling_settings_with_the_row():
    b = make_batch(max_reqs=3, max_len_inp=8)
    b.add(req_id="A", token_ids=[1], block_ids=[0], params=SamplingParams(temperature=0.0, max_tokens=2))
    b.add(req_id="B", token_ids=[1], block_ids=[1], params=SamplingParams(max_tokens=2))
    b.add(req_id="C", token_ids=[1], block_ids=[2], params=SamplingParams(temperature=0.7, top_p=0.8, top_k=20,
                                                               max_tokens=3, seed=5, stop_token_ids=[9],
                                                               ignore_eos=True))
    gen_c = b.generator[2]
    b.remove("B")
    b.condense()                                   # C moves from row 2 into row 1
    assert b.req_ids[:2] == ["A", "C"]
    assert abs(b.temperature[1].item() - 0.7) < 1e-6 and abs(b.top_p[1].item() - 0.8) < 1e-6
    assert b.top_k[1].item() == 20 and b.ignore_eos[1].item() and b.max_new[1].item() == 3
    assert b.stop_token_ids[1] == {9} and b.generator[1] is gen_c
    assert b.generator[2] is None and b.stop_token_ids[2] == set()

