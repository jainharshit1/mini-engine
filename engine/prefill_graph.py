"""Prefill graphs: steps that contain a prefill, recorded once at startup and replayed with one launch.
See architecture_docs/gpu.md, "Recorded prefill steps". The idea and its reasons: engine/decode_graph.py.

Such a step has N new tokens (whole prompts, chunks, and 1 token of everybody who is decoding), and N is different
every time. A few sizes T are recorded; a step uses the smallest T >= N, and T - N dummy tokens fill it up.
The number of requests is fixed too: G = max_num_seqs + 1 rows.
    rows 0 .. R-1       the step's requests
    rows R .. G-2       empty: 0 tokens
    row  G-1            the padding request: it owns all T - N dummy tokens, which touch only the pool's padding block
As in every prefill, the last layer computes queries only for each request's last token: G of them.
Steps with more tokens than the largest size run job by job, as before. There the GPU's own work takes most of the time.
"""
import time
from functools import partial
import torch
from engine.attention_backends import FlashInferRecordedPrefill, flashinfer_workspace_bytes, running_total_from_zero
from engine.config import AUTO, OFF
from engine.decode_graph import PADDING_POSITION, PADDING_TOKEN_ID
from engine.qwen3 import compute_logits

# close together, because every dummy token costs GPU time: about 0.013 ms each on an RTX A5000 (architecture_docs/gpu.md)
TOKEN_SIZES_TO_RECORD = (128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024)


def token_sizes_to_record(num_rows, max_num_batched_tokens):
    """The T worth recording. FlashInfer needs T >= G; and one size that holds the token budget is enough."""
    sizes = []
    for size in TOKEN_SIZES_TO_RECORD:
        if size >= num_rows and (not sizes or sizes[-1] < max_num_batched_tokens):
            sizes.append(size)
    return sizes


class PrefillInputBuffers:
    """The fixed input tensors of one recorded size T, with G request rows. The first four have StepInput's names, so
    compute_logits reads either one:
        step_inp_tok_ids          [T] on the device: token IDs, the requests' tokens first, then the dummies
        position_of_token         [T] on the device: position of each token in its request
        cache_slot_of_token       [T] on the device: pool row where its K/V is written
        last_token_index_of_req   [G] on the device: each request's last token in this list (empty rows: 0, unused)
    and the attention tables, built on the CPU every step (the kernels' plans copy them into their own fixed tensors):
        first_query_index_of_req  [G+1] on the CPU: request r owns tokens first[r] .. first[r+1] - 1
        first_block_index_of_req  [G+1] on the CPU: request r owns block_ids[first[r] : first[r+1]]
        block_ids                 [P + padding] on the device: all block tables, one after another
        len_last_block_of_req     [G] on the CPU: positions used in each request's last block, 1 .. block_size
    Pinned memory and inputs_copied: see DecodeInputBuffers."""

    def __init__(self, num_tokens, num_rows, cache):
        self.num_tokens, self.num_rows, self.block_size = num_tokens, num_rows, cache.block_size       # T, G
        self.padding_block_id = cache.padding_block_id
        self.padding_cache_slot = cache.padding_block_id * cache.block_size
        self.max_num_block_ids = max_num_block_ids(num_tokens, num_rows, cache)
        on_gpu = cache.device.type == "cuda"
        self.token_inputs = torch.zeros(3, num_tokens, dtype=torch.long, device=cache.device)    # one tensor = one copy
        self.step_inp_tok_ids, self.position_of_token, self.cache_slot_of_token = self.token_inputs      # views of it
        self.pinned_token_inputs = torch.zeros(3, num_tokens, dtype=torch.long, pin_memory=on_gpu)
        self.last_token_index_of_req = torch.zeros(num_rows, dtype=torch.long, device=cache.device)
        self.pinned_last_token_index_of_req = torch.zeros(num_rows, dtype=torch.long, pin_memory=on_gpu)
        self.all_block_ids = torch.zeros(self.max_num_block_ids, dtype=torch.int32, device=cache.device)
        self.pinned_block_ids = torch.zeros(self.max_num_block_ids, dtype=torch.int32, pin_memory=on_gpu)
        self.inputs_copied = torch.cuda.Event() if on_gpu else None
        self.fill(None)

    def fill(self, step):
        """Copy one step (a StepInput on the CPU) in; everything it does not use becomes padding. None = only dummies."""
        if self.inputs_copied is not None:
            self.inputs_copied.synchronize()                 # normally long done
        num_reqs = 0 if step is None else len(step.num_new_tokens_of_req)                       # R
        num_real_tokens = 0 if step is None else len(step.step_inp_tok_ids)                     # N
        num_dummy_tokens = self.num_tokens - num_real_tokens                                    # T - N
        assert num_dummy_tokens >= 0, f"{num_real_tokens} tokens do not fit {self.num_tokens} recorded ones"
        assert num_reqs < self.num_rows, f"{num_reqs} requests do not fit {self.num_rows} rows (one is for padding)"

        token_inputs = torch.tensor([[PADDING_TOKEN_ID], [PADDING_POSITION],
                                     [self.padding_cache_slot]]).repeat(1, self.num_tokens)     # [3, T] on the CPU
        num_tokens_of_row = torch.zeros(self.num_rows, dtype=torch.long)                        # [G]
        num_tokens_of_row[-1] = num_dummy_tokens
        # a query sees the positions up to its own, so the padding request needs as many positions as tokens:
        # its table names the padding block again and again. Empty rows get 1 position, which nobody reads.
        num_positions_of_row = torch.ones(self.num_rows, dtype=torch.long)
        num_positions_of_row[-1] = max(num_dummy_tokens, 1)
        num_blocks_of_row = (num_positions_of_row + self.block_size - 1) // self.block_size     # [G] ceil
        last_token_index_of_row = torch.zeros(self.num_rows, dtype=torch.long)
        last_token_index_of_row[-1] = self.num_tokens - 1
        block_ids = torch.empty(0, dtype=torch.long)
        if step is not None:
            token_inputs[:, :num_real_tokens] = torch.stack([step.step_inp_tok_ids, step.position_of_token,
                                                             step.cache_slot_of_token])
            num_tokens_of_row[:num_reqs] = torch.tensor(step.num_new_tokens_of_req)
            num_positions_of_row[:num_reqs] = step.num_positions_of_req
            num_blocks_of_row[:num_reqs] = step.num_blocks_of_req
            last_token_index_of_row[:num_reqs] = step.last_token_index_of_req
            block_ids = step.block_ids
        num_padding_block_ids = int(num_blocks_of_row[num_reqs:].sum())
        block_ids = torch.cat([block_ids, torch.full((num_padding_block_ids,), self.padding_block_id)])

        self.pinned_token_inputs.copy_(token_inputs)
        self.token_inputs.copy_(self.pinned_token_inputs, non_blocking=True)
        self.pinned_last_token_index_of_req.copy_(last_token_index_of_row)
        self.last_token_index_of_req.copy_(self.pinned_last_token_index_of_req, non_blocking=True)
        num_block_ids = len(block_ids)
        self.pinned_block_ids[:num_block_ids] = block_ids
        self.block_ids = self.all_block_ids[:num_block_ids]
        self.block_ids.copy_(self.pinned_block_ids[:num_block_ids], non_blocking=True)
        self.first_query_index_of_req = running_total_from_zero(num_tokens_of_row)              # int32, ends at T
        self.first_block_index_of_req = running_total_from_zero(num_blocks_of_row)              # int32
        self.len_last_block_of_req = (num_positions_of_row - (num_blocks_of_row - 1) * self.block_size).to(torch.int32)

    def mark_copied(self):
        """Call after the last copy of a step was launched (the attention plans' included)."""
        if self.inputs_copied is not None:
            self.inputs_copied.record()


def max_num_block_ids(num_tokens, num_rows, cache):
    """The longest block_ids can get: full tables of all requests, and the padding request's."""
    return (num_rows - 1) * cache.max_blocks_per_req + max(1, cache.blocks_needed(num_tokens))


class PrefillGraphRunner:
    """The recordings of steps with a prefill. They share the decode recordings' space for passing results between
    jobs, because only one recording runs at a time."""

    def __init__(self, weights, cfg, cache, max_num_seqs, max_num_batched_tokens, decode_graphs, merged_layer=None):
        self.weights, self.cfg, self.cache, self.merged_layer = weights, cfg, cache, merged_layer
        self.decode_graphs = decode_graphs
        self.num_rows = max_num_seqs + 1                                                        # G
        self.sizes = token_sizes_to_record(self.num_rows, max_num_batched_tokens)               # every T
        self.buffers_of_size, self.attention_of_size = {}, {}
        self.recording_of_size, self.logits_of_size = {}, {}
        self.seconds_to_record = 0.0

    @torch.inference_mode()
    def record_all_sizes(self):
        start = time.perf_counter()
        workspace = torch.empty(flashinfer_workspace_bytes(self.cfg, self.sizes[-1], self.num_rows),
                                dtype=torch.uint8, device=self.cache.device)
        for size in reversed(self.sizes):                    # largest first, as for decode
            buffers = PrefillInputBuffers(size, self.num_rows, self.cache)                      # only dummies
            attention = FlashInferRecordedPrefill(self.cfg, self.cache, size, self.num_rows,
                                                  buffers.max_num_block_ids, workspace)
            attention.plan(buffers)
            compute = partial(compute_logits, buffers, self.weights, self.cfg, self.cache, attention, self.merged_layer)
            compute()                                        # not recorded: compiles and loads the kernels
            self.recording_of_size[size], self.logits_of_size[size] = self.decode_graphs.record_jobs(compute)
            self.buffers_of_size[size], self.attention_of_size[size] = buffers, attention
        self.seconds_to_record = time.perf_counter() - start

    def can_run(self, step):
        return len(step.step_inp_tok_ids) <= self.sizes[-1] and len(step.num_new_tokens_of_req) < self.num_rows

    def run(self, step):
        """One step (a StepInput still on the CPU) -> logits [R, vocab] on the device. Only launched: the CPU does not
        wait. They are a view of the recording's output tensor: use them before the next step overwrites it."""
        num_reqs, num_real_tokens = len(step.num_new_tokens_of_req), len(step.step_inp_tok_ids)      # R, N
        size = next(size for size in self.sizes if size >= num_real_tokens)                     # T
        buffers = self.buffers_of_size[size]
        buffers.fill(step)
        self.attention_of_size[size].plan(buffers)                                              # on the CPU
        buffers.mark_copied()
        self.recording_of_size[size].replay()                                                   # one launch
        return self.logits_of_size[size][:num_reqs]


def make_prefill_graphs(mode, weights, cfg, cache, max_num_seqs, max_num_batched_tokens, decode_graphs, merged_layer=None):
    """mode: "off", "on", or "auto" (on whenever decode steps are recorded). Returns a PrefillGraphRunner, or None."""
    if mode == OFF:
        return None
    if decode_graphs is None:
        if mode == AUTO:
            return None
        raise ValueError("MINI_ENGINE_PREFILL_GRAPH=on needs recorded decode steps (MINI_ENGINE_DECODE_GRAPH)")
    runner = PrefillGraphRunner(weights, cfg, cache, max_num_seqs, max_num_batched_tokens, decode_graphs, merged_layer)
    if not runner.sizes:
        if mode == AUTO:
            return None
        raise ValueError(f"MINI_ENGINE_PREFILL_GRAPH=on allows at most {TOKEN_SIZES_TO_RECORD[-1] - 1} requests at "
                         f"once, max_num_seqs is {max_num_seqs}")
    runner.record_all_sizes()
    return runner
