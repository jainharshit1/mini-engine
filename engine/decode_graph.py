"""Decode graphs: the decode step's GPU jobs, recorded once at startup and replayed with one launch.
See architecture_docs/gpu.md, "Recorded decode steps".

Why: a decode step is about 1,500 small GPU jobs. Launched one by one from Python they took 17 of the step's 18 ms
(RTX A5000, 1 to 64 requests), while the GPU was mostly waiting. A CUDA graph keeps the finished list of jobs, so a
step costs one launch.

A recorded job names fixed memory addresses and a fixed number of rows, so
    - the inputs live in tensors made once per size (DecodeInputBuffers); every step copies new values into them
    - a few sizes S are recorded (1, 2, 4, 8, 16, 24, ...); R requests use the smallest S >= R, and the S - R
      padding rows are dummies: they read and write only the pool's padding block, and their result is dropped.
Steps with a prefill are not recorded (their size varies too much): forward_batch runs them as before.
"""
import time
from functools import partial
import torch
from engine.attention_backends import FLASHINFER_WORKSPACE_BYTES, FlashInferRecordedDecode, running_total_from_zero
from engine.config import AUTO, OFF
from engine.qwen3 import compute_logits

SMALL_SIZES = (1, 2, 4)                             # then every multiple of SIZE_STEP: at most SIZE_STEP - 1 dummies
SIZE_STEP = 8
PADDING_TOKEN_ID = 0
PADDING_POSITION = 0


def sizes_to_record(max_num_seqs):
    """64 -> [1, 2, 4, 8, 16, 24, ..., 64]. The largest is always max_num_seqs, so every decode step fits one."""
    sizes = {size for size in SMALL_SIZES if size < max_num_seqs}
    sizes.update(range(SIZE_STEP, max_num_seqs, SIZE_STEP))
    return sorted(sizes | {max_num_seqs})


class DecodeInputBuffers:
    """The fixed input tensors of one recorded size S. The first four names are those of StepInput, so
    compute_logits reads either one:
        step_inp_tok_ids          [S] on the device: each request's newest token
        position_of_token         [S] on the device: its position in the request
        cache_slot_of_token       [S] on the device: pool row where its K/V is written
        last_token_index_of_req   "every row": with 1 token per request, each token is its request's last one
    and the attention tables, built on the CPU every step (the kernel's plan copies them into its own fixed tensors):
        first_block_index_of_req  [S+1] on the CPU: request r owns block_ids[first[r] : first[r+1]]
        block_ids                 [P + S - R] on the device: all block tables, one after another; 1 padding block per dummy
        len_last_block_of_req     [S] on the CPU: positions used in each request's last block, 1 .. block_size

    An ordinary copy to the GPU makes the CPU wait until the GPU has finished everything launched before. That would
    undo preparing a step ahead, so values go through pinned memory (CPU memory the GPU reads by itself) with
    non_blocking copies. Pinned memory may be refilled only after the GPU has read it: inputs_copied tells when."""

    def __init__(self, num_rows, cache):
        self.num_rows, self.block_size = num_rows, cache.block_size
        self.padding_block_id = cache.padding_block_id
        self.padding_cache_slot = cache.padding_block_id * cache.block_size
        self.token_inputs = torch.zeros(3, num_rows, dtype=torch.long, device=cache.device)   # one tensor = one copy
        self.step_inp_tok_ids, self.position_of_token, self.cache_slot_of_token = self.token_inputs   # views of it
        self.last_token_index_of_req = slice(None)
        on_gpu = cache.device.type == "cuda"
        self.pinned_token_inputs = torch.zeros(3, num_rows, dtype=torch.long, pin_memory=on_gpu)
        self.pinned_row_in_previous_step = torch.zeros(num_rows, dtype=torch.long, pin_memory=on_gpu)
        self.row_in_previous_step = torch.zeros(num_rows, dtype=torch.long, device=cache.device)
        max_num_block_ids = num_rows * cache.max_blocks_per_req
        self.pinned_block_ids = torch.zeros(max_num_block_ids, dtype=torch.int32, pin_memory=on_gpu)
        self.all_block_ids = torch.zeros(max_num_block_ids, dtype=torch.int32, device=cache.device)
        self.inputs_copied = torch.cuda.Event() if on_gpu else None
        self.fill(None)

    def fill(self, step, token_ids_on_gpu=None, row_in_previous_step=None):
        """Copy one decode step in: rows 0 .. R-1 are its requests, the rest are dummies. None = only dummies.
        When the previous step's tokens are not known to the CPU yet, they are taken from the device:
            token_ids_on_gpu      [R of the previous step] the tokens it chose
            row_in_previous_step  R entries: where each request of this step was in the previous one"""
        if self.inputs_copied is not None:
            self.inputs_copied.synchronize()                 # normally long done
        num_reqs = 0 if step is None else len(step.num_new_tokens_of_req)                       # R
        num_dummies = self.num_rows - num_reqs
        assert num_dummies >= 0, f"{num_reqs} requests do not fit {self.num_rows} recorded rows"
        token_inputs = torch.tensor([[PADDING_TOKEN_ID], [PADDING_POSITION],
                                     [self.padding_cache_slot]]).repeat(1, self.num_rows)       # [3, S] on the CPU
        num_blocks_of_req = torch.ones(num_dummies, dtype=torch.long)
        block_ids = torch.full((num_dummies,), self.padding_block_id, dtype=torch.long)
        len_last_block_of_req = torch.ones(num_dummies, dtype=torch.long)
        if step is not None:
            token_inputs[:, :num_reqs] = torch.stack([step.step_inp_tok_ids, step.position_of_token,
                                                      step.cache_slot_of_token])
            num_blocks_of_req = torch.cat([step.num_blocks_of_req, num_blocks_of_req])
            block_ids = torch.cat([step.block_ids, block_ids])
            len_last_block_of_req = torch.cat([step.len_last_block_of_req, len_last_block_of_req])
        self.pinned_token_inputs.copy_(token_inputs)
        self.token_inputs.copy_(self.pinned_token_inputs, non_blocking=True)
        if token_ids_on_gpu is not None:
            self.pinned_row_in_previous_step[:num_reqs] = torch.tensor(row_in_previous_step)
            self.row_in_previous_step.copy_(self.pinned_row_in_previous_step, non_blocking=True)
            self.step_inp_tok_ids[:num_reqs] = token_ids_on_gpu[self.row_in_previous_step[:num_reqs]]
        self.first_block_index_of_req = running_total_from_zero(num_blocks_of_req)              # int32
        num_block_ids = len(block_ids)
        self.pinned_block_ids[:num_block_ids] = block_ids
        self.block_ids = self.all_block_ids[:num_block_ids]
        self.block_ids.copy_(self.pinned_block_ids[:num_block_ids], non_blocking=True)
        self.len_last_block_of_req = len_last_block_of_req.to(torch.int32)

    def mark_copied(self):
        """Call after the last copy of a step was launched (the attention plan's included)."""
        if self.inputs_copied is not None:
            self.inputs_copied.record()


class DecodeGraphRunner:
    """All recordings of one engine. The weights and the KV cache must stay where they are: their addresses are
    part of the recordings."""

    def __init__(self, weights, cfg, cache, max_num_seqs, merged_layer=None):
        self.weights, self.cfg, self.cache, self.merged_layer = weights, cfg, cache, merged_layer
        self.sizes = sizes_to_record(max_num_seqs)
        self.buffers_of_size, self.attention_of_size = {}, {}
        self.recording_of_size, self.logits_of_size = {}, {}
        self.seconds_to_record = 0.0

    @torch.inference_mode()
    def record_all_sizes(self):
        start = time.perf_counter()
        workspace = torch.empty(FLASHINFER_WORKSPACE_BYTES, dtype=torch.uint8, device=self.cache.device)
        self.shared_memory_pool = None                       # results passed between jobs: one space for all sizes
        for size in reversed(self.sizes):                    # largest first: the smaller ones fit in its space
            buffers = DecodeInputBuffers(size, self.cache)   # only dummies: recording touches no request's blocks
            attention = FlashInferRecordedDecode(self.cfg, self.cache, size, workspace)
            attention.plan(buffers)
            compute = partial(compute_logits, buffers, self.weights, self.cfg, self.cache, attention,
                              self.merged_layer)
            compute()                                        # not recorded: compiles and loads the kernels, which
                                                             # must not happen in the middle of a recording
            self.recording_of_size[size], self.logits_of_size[size] = self._record(compute)
            self.buffers_of_size[size], self.attention_of_size[size] = buffers, attention
        self.seconds_to_record = time.perf_counter() - start

    def _record(self, compute):
        """Record the GPU jobs that compute() launches -> (recording, its output tensor)."""
        recording = torch.cuda.CUDAGraph()
        with torch.cuda.graph(recording, pool=self.shared_memory_pool):
            logits = compute()                               # the jobs are written down, not run
        self.shared_memory_pool = recording.pool()
        return recording, logits

    def can_run(self, step):
        """Only pure decode: exactly 1 new token per request. Anything with a longer prompt chunk: no."""
        num_new_tokens_of_req = step.num_new_tokens_of_req
        return len(num_new_tokens_of_req) <= self.sizes[-1] and all(n == 1 for n in num_new_tokens_of_req)

    def run(self, step, token_ids_on_gpu=None, row_in_previous_step=None):
        """One decode step (a StepInput still on the CPU) -> logits [R, vocab] on the device. Only launched: the CPU
        does not wait for the result. The last two arguments: see DecodeInputBuffers.fill.
        They are a view of the recording's output tensor: use them before the next step overwrites it."""
        num_reqs = len(step.num_new_tokens_of_req)                                    # R
        size = next(size for size in self.sizes if size >= num_reqs)                  # S
        buffers = self.buffers_of_size[size]
        buffers.fill(step, token_ids_on_gpu, row_in_previous_step)
        self.attention_of_size[size].plan(buffers)                                    # on the CPU: cannot be recorded
        buffers.mark_copied()
        self.recording_of_size[size].replay()                                         # one launch for the whole model
        return self.logits_of_size[size][:num_reqs]


def make_decode_graphs(mode, weights, cfg, cache, attention_backend, max_num_seqs, merged_layer=None):
    """mode: "off", "on", or "auto" (on whenever it can run here). Returns a DecodeGraphRunner, or None."""
    if mode == OFF:
        return None
    if attention_backend.name != "flashinfer":               # which also means: not on a GPU
        if mode == AUTO:
            return None
        raise ValueError(f"MINI_ENGINE_DECODE_GRAPH=on needs the flashinfer attention backend on an NVIDIA GPU, "
                         f"this engine uses {attention_backend.name} on {cache.device}")
    runner = DecodeGraphRunner(weights, cfg, cache, max_num_seqs, merged_layer)
    runner.record_all_sizes()
    return runner
