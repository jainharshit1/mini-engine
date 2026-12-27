"""engine/attention_backends.py and the GPU path.
Most of this runs without a GPU:
    - FakeFlashInfer follows FlashInfer's documented rules in slow, plain Python, so a wrong plan (lengths,
      block order, mask) gives wrong tokens here.
    - fake CUDA tensors have a device and a shape but no numbers. PyTorch raises an error when a CPU and a CUDA
      tensor meet in one operation: the most common mistake when moving code to a GPU.
The last tests need a real GPU (and FlashInfer) and are skipped elsewhere."""
import importlib.util
import math
import types
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
import engine.attention_backends as attention_backends
from engine.attention_backends import FlashInferAttentionBackend, TorchAttentionBackend, make_attention_backend
from engine.input_batch import InputBatch
from engine.kv_cache import BlockPool
from engine.llm_engine import LLMEngine
from engine.qwen3 import add_rope_table, forward_batch
import engine.sampler as sampler
from engine.sampler import sample
from engine.sampling_params import SamplingParams
from tests.tiny_model import CFG, make_tiny_weights

PROMPTS = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20], [21, 22, 23], [1, 2, 3, 4, 5, 6, 7, 8, 30]]
needs_flashinfer_gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or importlib.util.find_spec("flashinfer") is None, reason="needs a GPU and FlashInfer")
# fake CUDA tensors need no GPU, but PyTorch must be built with CUDA code (the default Windows build is CPU-only)
needs_cuda_build = pytest.mark.skipif(not torch.backends.cuda.is_built(), reason="needs a PyTorch build with CUDA")
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def slow_paged_attention(q, k_v_blocks, first_query, first_block, block_ids, len_last_block):
    """What the kernel must compute, one query and one head at a time, reading only the blocks it was given."""
    k_blocks, v_blocks = k_v_blocks
    block_size, num_kv_heads, D = k_blocks.shape[1:]
    group = q.shape[1] // num_kv_heads
    out = torch.full_like(q, float("nan"))
    for r in range(len(first_block) - 1):
        blocks = block_ids[first_block[r]:first_block[r + 1]].long()
        end = (len(blocks) - 1) * block_size + int(len_last_block[r])
        keys, values = k_blocks[blocks].flatten(0, 1)[:end], v_blocks[blocks].flatten(0, 1)[:end]     # [end, KV, D]
        num_queries = int(first_query[r + 1] - first_query[r])
        for i in range(num_queries):
            visible = end - num_queries + i + 1                        # causal, lined up at the end
            for head in range(q.shape[1]):
                scores = keys[:visible, head // group] @ q[first_query[r] + i, head] / math.sqrt(D)
                out[first_query[r] + i, head] = torch.softmax(scores, 0) @ values[:visible, head // group]
    return out


class FakePrefillKernel:
    num_runs = 0

    def __init__(self, workspace, kv_layout):
        assert kv_layout == "NHD"

    def plan(self, qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, num_qo_heads, num_kv_heads,
             head_dim_qk, page_size, causal=False, q_data_type="float16", kv_data_type=None):
        assert causal, "a prompt needs the causal mask"
        self.check(paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, page_size)
        assert qo_indptr.dtype == torch.int32
        self.layout = (qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len)

    @staticmethod
    def check(indptr, indices, last_page_len, page_size):
        assert indptr.dtype == indices.dtype == last_page_len.dtype == torch.int32
        assert indptr[0] == 0 and indptr[-1] == len(indices)
        assert bool(((last_page_len >= 1) & (last_page_len <= page_size)).all())

    def run(self, q, paged_kv_cache):
        type(self).num_runs += 1
        assert q.shape[0] == self.layout[0][-1], "queries do not match the plan"
        return slow_paged_attention(q, paged_kv_cache, *self.layout)


class FakeDecodeKernel(FakePrefillKernel):
    num_runs = 0

    def plan(self, indptr, indices, last_page_len, num_qo_heads, num_kv_heads, head_dim, page_size,
             q_data_type="float16", kv_data_type=None):
        self.check(indptr, indices, last_page_len, page_size)
        self.layout = (torch.arange(len(indptr), dtype=torch.int32), indptr, indices, last_page_len)   # 1 query each


@pytest.fixture
def fake_flashinfer(monkeypatch):
    module = types.SimpleNamespace(BatchPrefillWithPagedKVCacheWrapper=FakePrefillKernel,
                                   BatchDecodeWithPagedKVCacheWrapper=FakeDecodeKernel)
    monkeypatch.setitem(__import__("sys").modules, "flashinfer", module)
    monkeypatch.setattr(attention_backends, "_why_flashinfer_cannot_run", lambda cache: None)
    FakePrefillKernel.num_runs = FakeDecodeKernel.num_runs = 0


def run_engine(attention_backend, weights=None, **sizes):
    """Three requests, the second and third arriving later. Returns every request's tokens."""
    engine = LLMEngine(weights or make_tiny_weights(), CFG, max_len_cache=40, block_size=8, max_num_seqs=3,
                       attention_backend=attention_backend, **sizes)
    outputs = {i: [] for i in range(len(PROMPTS))}
    for i, prompt in enumerate(PROMPTS):
        engine.add_request(i, prompt, SamplingParams(temperature=0, max_tokens=12))
        for output in engine.step():
            outputs[output.request_id].append(output.token_id)
    while engine.has_unfinished_requests():
        for output in engine.step():
            outputs[output.request_id].append(output.token_id)
    return outputs, engine


@pytest.mark.parametrize("sizes", [
    dict(max_num_batched_tokens=64),                                   # whole prompts next to decodes
    dict(max_num_batched_tokens=6),                                    # chunked prefill
    dict(max_num_batched_tokens=6, num_blocks=7, admission_reserve_blocks=1),   # preemption too
])
def test_flashinfer_plan_gives_the_same_tokens(fake_flashinfer, sizes):
    expected, _ = run_engine("torch", **sizes)
    actual, engine = run_engine("flashinfer", **sizes)
    assert engine.attention_backend.name == "flashinfer"
    assert actual == expected
    assert FakePrefillKernel.num_runs > 0 and FakeDecodeKernel.num_runs > 0
    if "num_blocks" in sizes:
        assert engine.scheduler.num_preemptions_total > 0, "this case is meant to preempt"


def test_one_kernel_launch_per_layer(fake_flashinfer):
    engine = LLMEngine(make_tiny_weights(), CFG, max_len_cache=40, block_size=8, max_num_seqs=3,
                       max_num_batched_tokens=64, attention_backend="flashinfer")
    for i, prompt in enumerate(PROMPTS):
        engine.add_request(i, prompt, SamplingParams(temperature=0, max_tokens=5))
    num_layers = CFG["num_hidden_layers"]
    engine.step()                                                      # prefill: last layer has 1 query per request
    assert (FakePrefillKernel.num_runs, FakeDecodeKernel.num_runs) == (num_layers - 1, 1)
    engine.step()                                                      # all three decode
    assert (FakePrefillKernel.num_runs, FakeDecodeKernel.num_runs) == (num_layers - 1, 1 + num_layers)


def test_paged_view_is_the_same_memory():
    cache = BlockPool(CFG, num_blocks=4, max_len_cache=32, block_size=8)
    k_blocks, v_blocks = cache.paged_k_v(1)
    assert k_blocks.shape == (4 + 1, 8, CFG["num_key_value_heads"], CFG["head_dim"])       # + the padding block
    cache.k[1, 2 * 8 + 5] = 7.0                                        # block 2, offset 5
    assert bool((k_blocks[2, 5] == 7.0).all()) and k_blocks.data_ptr() == cache.k[1].data_ptr()


def test_backend_choice_on_the_cpu():
    cache = BlockPool(CFG, num_blocks=4, max_len_cache=32, block_size=8)
    assert isinstance(make_attention_backend("auto", CFG, cache), TorchAttentionBackend)
    with pytest.raises(ValueError, match="needs an NVIDIA GPU"):
        make_attention_backend("flashinfer", CFG, cache)


@needs_cuda_build
def test_everything_the_model_reads_is_on_the_gpu():
    """PyTorch allows a CPU index into a GPU tensor (slowly, with a hidden copy), so the test below cannot
    catch a forgotten index: check those tensors by name."""
    batch = InputBatch(max_reqs=1, max_len_inp=40, max_blocks_per_req=5, block_size=8)
    batch.add("a", PROMPTS[0], [0, 1, 2], SamplingParams(temperature=0, max_tokens=4))
    step = batch.prepare()
    with FakeTensorMode(allow_non_fake_inputs=True):
        moved = step.to("cuda")
        for name in ("step_inp_tok_ids", "position_of_token", "cache_slot_of_token", "last_token_index_of_req"):
            assert getattr(moved, name).device.type == "cuda", name
        weights = {"model.embed_tokens.weight": torch.empty(2, 2, device="cuda")}
        add_rope_table(weights, CFG)
        assert {w.device.type for w in weights.values()} == {"cuda"}


@needs_cuda_build
def test_no_cpu_tensor_meets_a_gpu_tensor(monkeypatch):
    """prepare() -> forward_batch -> sample with weights, cache and logits on a (fake) GPU."""
    answers = iter([False, True, True])      # all greedy? any top-k? any top-p? (fake tensors hold no numbers)

    def bool_asked_on_the_cpu(tensor):
        assert tensor.device.type == "cpu", "a yes/no question to the GPU makes the CPU wait"
        return next(answers)
    monkeypatch.setattr(sampler, "bool", bool_asked_on_the_cpu, raising=False)
    batch = InputBatch(max_reqs=2, max_len_inp=40, max_blocks_per_req=5, block_size=8)
    batch.add("prefill", PROMPTS[0], [0, 1, 2], SamplingParams(temperature=0.8, top_k=5, top_p=0.9, max_tokens=4))
    batch.add("decode", PROMPTS[2], [3, 4], SamplingParams(temperature=0, max_tokens=4), num_tokens_cached=8)
    step = batch.prepare()
    with FakeTensorMode(allow_non_fake_inputs=True) as mode, torch.inference_mode(False), torch.no_grad():
        weights = {name: torch.empty(w.shape, dtype=torch.float16, device="cuda") for name, w in make_tiny_weights().items()}
        cache = BlockPool(CFG, num_blocks=6, max_len_cache=40, block_size=8, dtype=torch.float16, device="cuda")
        logits = forward_batch(step, weights, CFG, cache)
        assert logits.shape == (2, CFG["vocab_size"]) and logits.device.type == "cuda"
        next_ids = sample(logits, batch.temperature[:2], batch.top_k[:2], batch.top_p[:2], [None, None])
        assert next_ids.shape == (2,) and next_ids.device.type == "cuda"


@needs_gpu
def test_gpu_logits_match_cpu():
    """The real GPU version of the test above, FP32 on both sides, plus the sampler on the GPU."""
    batch = InputBatch(max_reqs=2, max_len_inp=40, max_blocks_per_req=5, block_size=8)
    batch.add(0, PROMPTS[0], [0, 1, 2], SamplingParams(temperature=0.8, top_k=5, top_p=0.9, max_tokens=4))
    batch.add(1, PROMPTS[1], [3], SamplingParams(temperature=0, max_tokens=4))
    logits = {}
    for device in ("cpu", "cuda"):
        weights = {name: w.to(device) for name, w in make_tiny_weights().items()}
        cache = BlockPool(CFG, num_blocks=6, max_len_cache=40, block_size=8, dtype=torch.float32, device=device)
        logits[device] = forward_batch(batch.prepare(), weights, CFG, cache)
    assert torch.allclose(logits["cpu"], logits["cuda"].cpu(), atol=1e-3)
    seeded = [torch.Generator("cuda").manual_seed(1), None]
    ids = sample(logits["cuda"], batch.temperature[:2], batch.top_k[:2], batch.top_p[:2], seeded).cpu()
    assert ids[1] == logits["cpu"][1].argmax() and ids[0] in logits["cpu"][0].topk(5).indices


@needs_flashinfer_gpu
@pytest.mark.parametrize("num_new_tokens", [(20, 3, 9), (1, 1, 1), (4, 1, 9)])
def test_real_flashinfer_matches_torch_backend(num_new_tokens):
    """The same queries and the same cache through both backends: prefill, decode and mixed steps."""
    cfg = {**CFG, "head_dim": 128}      # Qwen3 size: FlashInfer ships this kernel ready-made
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    cache = BlockPool(cfg, num_blocks=9, max_len_cache=40, block_size=16, dtype=dtype, device="cuda")
    cache.k.normal_(), cache.v.normal_()
    batch = InputBatch(max_reqs=3, max_len_inp=40, max_blocks_per_req=3, block_size=16)
    for i, (prompt, blocks, n) in enumerate(zip(PROMPTS, [[7, 2], [5], [0]], num_new_tokens)):
        batch.add(i, prompt, blocks, SamplingParams(temperature=0, max_tokens=4), num_tokens_cached=len(prompt) - n)
    step = batch.prepare().to("cuda")
    q_all = torch.randn(sum(num_new_tokens), cfg["num_attention_heads"], cfg["head_dim"], dtype=dtype, device="cuda")
    backends = [TorchAttentionBackend(cfg, cache), FlashInferAttentionBackend(cfg, cache)]
    for is_last_layer in (False, True):
        q = q_all[step.last_token_index_of_req] if is_last_layer else q_all
        expected, actual = [], []
        for backend, results in zip(backends, (expected, actual)):
            backend.plan_step(step)
            results.append(backend.run(q, 1, cache, is_last_layer).float())
        assert torch.allclose(expected[0], actual[0], atol=3e-2), (expected[0] - actual[0]).abs().max()
