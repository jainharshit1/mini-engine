import torch
from engine.input_batch import InputBatch

def test_prepare_mixes_prefill_and_decode_and_join():
    b = InputBatch(max_reqs=3, max_len=16)
    b.add(req_id="a", prompt=[1, 2, 3], slot=0, max_new_tokens=4)
    b.add(req_id="b", prompt=[7, 8], slot=1, max_new_tokens=4)
    step = b.prepare()
    assert step.input_ids.tolist() == [1, 2, 3, 7, 8]
    assert step.positions.tolist() == [0, 1, 2, 0, 1]
    assert step.slots == [0, 1] and step.starts == [0, 0] and step.lengths == [3, 2]
    assert step.last_rows.tolist() == [2, 4]
    b.append_tokens(torch.tensor([4, 9]))
    b.add(req_id="c", prompt=[20, 21], slot=2, max_new_tokens=4)
    step = b.prepare()
    assert step.input_ids.tolist() == [4, 9, 20, 21]
    assert step.positions.tolist() == [3, 2, 0, 1]
    assert step.starts == [3, 2, 0] and step.lengths == [1, 1, 2]
    assert step.last_rows.tolist() == [0, 1, 3]

def test_condense_moves_last_rows_into_holes():
    b = InputBatch(max_reqs=6, max_len=8)
    for i, name in enumerate("ABCDEF"):
        b.add(req_id=name, prompt=[i + 1] * (i + 1), slot=i, max_new_tokens=2)
    b.remove("B"); b.remove("D")
    b.condense()
    assert b.num_reqs == 4
    assert b.req_ids[:4] == ["A", "F", "C", "E"]
    assert b.req_id_to_row == {"A": 0, "F": 1, "C": 2, "E": 3}
    assert b.num_tokens[1].item() == 6 and b.slot[1].item() == 5
    assert b.token_ids[1, :6].tolist() == [6] * 6

def test_condense_no_moves_when_last_rows_finish():
    b = InputBatch(max_reqs=4, max_len=8)
    for name in "ABCD":
        b.add(req_id=name, prompt=[1], slot=0, max_new_tokens=1)
    b.remove("C"); b.remove("D")
    b.condense()
    assert b.num_reqs == 2 and b.req_ids[:2] == ["A", "B"]

def test_condense_first_and_last_finish():
    b = InputBatch(max_reqs=4, max_len=8)
    for name in "ABCD":
        b.add(req_id=name, prompt=[1], slot=0, max_new_tokens=1)
    b.remove("A"); b.remove("D")
    b.condense()
    assert b.num_reqs == 2 and b.req_ids[:2] == ["C", "B"]
    assert b.req_id_to_row == {"C": 0, "B": 1}