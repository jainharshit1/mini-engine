"""Attention backends: the code that computes attention for one engine step, and nothing else.
    torch       plain PyTorch operations, one request at a time, copying its K/V out of the pool. Works on
                every device and precision: the reference the others are checked against.
    flashinfer  FlashInfer's paged attention kernels (GPU only): one kernel launch per layer for all requests,
                reading K/V in place through the block tables.
See architecture_docs/gpu.md. A backend has two methods:
    plan_step(step)                          once per engine step, before the first layer
    run(q, layer, cache, is_last_layer)      once per layer: [Q, H, D] queries -> [Q, H, D] mixed values
Q = N (every new token) normally, Q = R (each request's last token) in the last layer.
Each query attends to its own request's positions 0 .. its own position."""
import importlib.util
import math
import warnings
import torch
from engine.config import AUTO

# memory FlashInfer uses to split one long request over several thread blocks (its documented recommendation)
FLASHINFER_WORKSPACE_BYTES = 128 * 1024 * 1024
FLASHINFER_MAX_QUERY_TILE = 128                     # rows its prefill kernel handles together: 16, 64 or 128
FLASHINFER_DTYPES = (torch.bfloat16, torch.float16)


class TorchAttentionBackend:
    name = "torch"

    def __init__(self, cfg, cache):
        self.num_heads, self.num_kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]

    def plan_step(self, step):
        self.num_new_tokens_of_req = step.num_new_tokens_of_req
        self.num_positions_of_req = step.num_positions_of_req.tolist()
        self.cache_slots_of_req = [slots.to(step.cache_slot_of_token.device) for slots in step.cache_slots_of_req]

    def run(self, q, layer, cache, is_last_layer):
        H, KV, D = self.num_heads, self.num_kv_heads, self.head_dim
        G = H // KV                                                    # query heads sharing each KV head
        out = torch.empty_like(q)                                      # [Q, H, D]
        first_query_index_of_req = 0                                   # where this request's queries start in q / out
        for cache_slots, end, num_new_tokens_of_req in zip(
                self.cache_slots_of_req, self.num_positions_of_req, self.num_new_tokens_of_req):
            # shape comments below: nq = num_queries_of_req
            num_queries_of_req = 1 if is_last_layer else num_new_tokens_of_req
            query_rows = slice(first_query_index_of_req, first_query_index_of_req + num_queries_of_req)
            keys = cache.k[layer][cache_slots].transpose(0, 1)         # gather its blocks: [end, KV, D] -> [KV, end, D]
            vals = cache.v[layer][cache_slots].transpose(0, 1)

            qs = (q[query_rows].view(num_queries_of_req, KV, G, D).permute(1, 2, 0, 3)
                  .reshape(KV, G * num_queries_of_req, D))             # [KV, G*nq, D]
            scores = (qs @ keys.transpose(-1, -2)) / math.sqrt(D)      # [KV, G*nq, end]
            q_pos = torch.arange(end - num_queries_of_req, end, device=q.device).repeat(G)   # [G*nq] its last nq positions
            k_pos = torch.arange(end, device=q.device)                 # [end]
            scores = scores.masked_fill(k_pos[None, :] > q_pos[:, None], float("-inf"))
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)

            o = probs @ vals                                           # [KV, G*nq, D]
            out[query_rows] = (o.view(KV, G, num_queries_of_req, D).permute(2, 0, 1, 3)
                               .reshape(num_queries_of_req, H, D))     # [nq, H, D]
            first_query_index_of_req += num_queries_of_req
        return out


class FlashInferAttentionBackend:
    """Two FlashInfer kernels, as in vLLM:
        prefill kernel  any number of queries per request, causal mask lined up at the end: a query that is
                        i-th from the end sees all but the last i positions. That is exactly a prompt chunk.
        decode kernel   exactly 1 query per request, which sees all its positions (no mask needed).
    plan() looks at the lengths on the CPU and shares the work out between thread blocks; the plan is then
    reused by every layer, because the block tables are the same in all of them."""
    name = "flashinfer"

    def __init__(self, cfg, cache):
        import flashinfer                                              # here: only GPU machines have it
        self.cache = cache
        self.kernel_sizes = dict(num_qo_heads=cfg["num_attention_heads"], num_kv_heads=cfg["num_key_value_heads"],
                                 page_size=cache.block_size, q_data_type=cache.k.dtype, kv_data_type=cache.k.dtype)
        self.head_dim = cfg["head_dim"]
        workspace = torch.empty(FLASHINFER_WORKSPACE_BYTES, dtype=torch.uint8, device=cache.device)
        # one workspace for both: they never run at the same time. NHD = our order [position, head, head_dim]
        self.prefill_kernel = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
        self.decode_kernel = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD")
        self.every_req_has_one_query = False                           # set by plan_step

    def plan_step(self, step):
        """Turn the step into FlashInfer's description of the batch. Example, block size 4, two requests
        with 6 and 3 positions, blocks [7, 2] and [5]:
            block_ids                [7, 2, 5]   all block tables one after another
            first_block_index_of_req [0, 2, 3]   request r owns block_ids[first[r] : first[r+1]]
            len_last_block_of_req    [2, 3]      positions used in each request's last block"""
        first_block_index_of_req = running_total_from_zero(step.num_blocks_of_req)                    # [R+1]
        len_last_block_of_req = step.len_last_block_of_req.to(torch.int32)                             # [R] 1..block_size
        block_ids = step.block_ids.to(self.cache.device, torch.int32)                                  # [P]

        # the last layer has 1 query per request in every step; the other layers only when nobody prefills
        self.decode_kernel.plan(indptr=first_block_index_of_req, indices=block_ids,
                                last_page_len=len_last_block_of_req, head_dim=self.head_dim, **self.kernel_sizes)
        self.every_req_has_one_query = all(n == 1 for n in step.num_new_tokens_of_req)
        if not self.every_req_has_one_query:
            first_query_index_of_req = running_total_from_zero(torch.tensor(step.num_new_tokens_of_req))   # [R+1]
            self.prefill_kernel.plan(qo_indptr=first_query_index_of_req, paged_kv_indptr=first_block_index_of_req,
                                     paged_kv_indices=block_ids, paged_kv_last_page_len=len_last_block_of_req,
                                     head_dim_qk=self.head_dim, causal=True, **self.kernel_sizes)

    def run(self, q, layer, cache, is_last_layer):
        use_decode_kernel = is_last_layer or self.every_req_has_one_query
        kernel = self.decode_kernel if use_decode_kernel else self.prefill_kernel
        return kernel.run(q, cache.paged_k_v(layer))                   # one launch: [Q, H, D] -> [Q, H, D]


class FlashInferRecordedDecode:
    """FlashInfer's decode kernel for a recorded decode step of num_rows requests (engine/decode_graph.py).
    In its recording mode the kernel launch depends only on num_rows, and the kernel reads every length and block
    ID from fixed tensors on the GPU. plan() refills those before each replay; it runs on the CPU and is never
    part of the recording. run() is called only while recording."""
    name = "flashinfer"

    def __init__(self, cfg, cache, num_rows, workspace, max_num_block_ids=None):
        import flashinfer
        self.sizes = dict(num_qo_heads=cfg["num_attention_heads"], num_kv_heads=cfg["num_key_value_heads"],
                          head_dim=cfg["head_dim"], page_size=cache.block_size, q_data_type=cache.k.dtype,
                          kv_data_type=cache.k.dtype)
        fixed_tensor = lambda length: torch.zeros(length, dtype=torch.int32, device=cache.device)
        self.kernel = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, kv_layout="NHD", use_cuda_graph=True, paged_kv_indptr_buffer=fixed_tensor(num_rows + 1),
            paged_kv_indices_buffer=fixed_tensor(max_num_block_ids or num_rows * cache.max_blocks_per_req),
            paged_kv_last_page_len_buffer=fixed_tensor(num_rows))
        self.launch_info = None                                        # what the recording was made with

    def plan(self, buffers):
        self.kernel.plan(indptr=buffers.first_block_index_of_req, indices=buffers.block_ids,
                         last_page_len=buffers.len_last_block_of_req, **self.sizes)
        self.launch_info = check_launch_is_the_recorded_one(self.kernel, self.launch_info, "MINI_ENGINE_DECODE_GRAPH")

    def run(self, q, layer, cache, is_last_layer):
        return self.kernel.run(q, cache.paged_k_v(layer))              # 1 query per request in every layer


class FlashInferRecordedPrefill:
    """The attention of a recorded step with a prefill: num_tokens tokens of num_rows requests, some of them padding
    (engine/prefill_graph.py). FlashInfer's prefill kernel in its recording mode for all layers but the last; there,
    with 1 query per request, the recorded decode kernel. plan() and run(): see FlashInferRecordedDecode."""
    name = "flashinfer"

    def __init__(self, cfg, cache, num_tokens, num_rows, max_num_block_ids, workspace):
        import flashinfer
        self.sizes = dict(num_qo_heads=cfg["num_attention_heads"], num_kv_heads=cfg["num_key_value_heads"],
                          head_dim_qk=cfg["head_dim"], page_size=cache.block_size, q_data_type=cache.k.dtype,
                          kv_data_type=cache.k.dtype)
        self.num_tokens = num_tokens
        fixed_tensor = lambda length: torch.zeros(length, dtype=torch.int32, device=cache.device)
        self.kernel = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace, kv_layout="NHD", use_cuda_graph=True, qo_indptr_buf=fixed_tensor(num_rows + 1),
            paged_kv_indptr_buf=fixed_tensor(num_rows + 1), paged_kv_indices_buf=fixed_tensor(max_num_block_ids),
            paged_kv_last_page_len_buf=fixed_tensor(num_rows))
        self.last_layer = FlashInferRecordedDecode(cfg, cache, num_rows, workspace, max_num_block_ids)
        self.launch_info = None                                        # what the recording was made with

    def plan(self, buffers):
        assert int(buffers.first_query_index_of_req[-1]) == self.num_tokens, "a recording needs all its tokens"
        self.kernel.plan(qo_indptr=buffers.first_query_index_of_req, paged_kv_indptr=buffers.first_block_index_of_req,
                         paged_kv_indices=buffers.block_ids, paged_kv_last_page_len=buffers.len_last_block_of_req,
                         causal=True, **self.sizes)
        self.launch_info = check_launch_is_the_recorded_one(self.kernel, self.launch_info, "MINI_ENGINE_PREFILL_GRAPH")
        self.last_layer.plan(buffers)

    def run(self, q, layer, cache, is_last_layer):
        if is_last_layer:
            return self.last_layer.run(q, layer, cache, is_last_layer)            # [G, H, D]
        return self.kernel.run(q, cache.paged_k_v(layer))                         # [T, H, D]


def check_launch_is_the_recorded_one(kernel, recorded_launch_info, setting):
    """The sizes and offsets of a kernel's launch are part of its recording. Returns them (the first plan sets them);
    raises if a later plan wants others, because a replay would then compute something wrong."""
    launch_info = list(getattr(kernel, "_plan_info", None) or [])
    if recorded_launch_info is not None and launch_info != recorded_launch_info:
        raise RuntimeError(f"FlashInfer planned another launch ({launch_info}) than the recorded one "
                           f"({recorded_launch_info}); run with {setting}=off")
    return launch_info


def flashinfer_workspace_bytes(cfg, num_tokens, num_rows):
    """Space for the recorded prefill kernel's partial results. It cuts the queries into tiles of at most 128 rows (a row
    = one query of one head in a K/V head's group), at most one partly empty tile per request, and stores
    head_dim + 1 32-bit numbers per row and K/V head."""
    H, KV, D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    tile = FLASHINFER_MAX_QUERY_TILE
    num_tiles = math.ceil(num_tokens * (H // KV) / tile) + num_rows
    return max(FLASHINFER_WORKSPACE_BYTES, H * num_tiles * tile * (D + 1) * 4)


def running_total_from_zero(counts):
    """[3, 1, 2] -> [0, 3, 4, 6] (int32): where each request's part starts, and the end of the last one."""
    return torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)]).to(torch.int32)


def make_attention_backend(name, cfg, cache):
    """name: "torch", "flashinfer" or "auto" (flashinfer when it can run here, else torch)."""
    reason = _why_flashinfer_cannot_run(cache)
    if name == AUTO:
        name = "torch" if reason else "flashinfer"
        if reason and cache.device.type == "cuda":                     # works, but slowly: say so
            warnings.warn(f"running the slow torch attention on the GPU: {reason}")
    if name == "torch":
        return TorchAttentionBackend(cfg, cache)
    if name == "flashinfer":
        if reason:
            raise ValueError(f"the flashinfer attention backend cannot run: {reason}")
        return FlashInferAttentionBackend(cfg, cache)
    raise ValueError(f"unknown attention backend {name!r}")


def _why_flashinfer_cannot_run(cache):
    """None if it can."""
    if cache.device.type != "cuda":
        return f"it needs an NVIDIA GPU, the KV cache is on {cache.device}"
    if cache.k.dtype not in FLASHINFER_DTYPES:
        return f"it needs bfloat16 or float16, the KV cache is {cache.k.dtype}"
    if importlib.util.find_spec("flashinfer") is None:
        return "it is not installed (pip install flashinfer-python)"
    return None
