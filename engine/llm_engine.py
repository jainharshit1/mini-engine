"""The engine: add requests at any time, run one step at a time (continuous batching).
See architecture_docs/scheduling.md for the flow diagrams."""
import dataclasses
import torch
from engine.attention_backends import make_attention_backend
from engine.config import OFF, load_settings
from engine.decode_graph import make_decode_graphs
from engine.prefill_graph import make_prefill_graphs
from engine.merged_layer import make_merged_layer
from engine.input_batch import UNKNOWN_TOKEN_ID, InputBatch
from engine.kv_cache import BlockPool
from engine.request import Request, RequestOutput
from engine.sampler import sample
from engine.sampling_params import SamplingParams
from engine.scheduler import Scheduler
from engine.qwen3 import forward_batch


class LLMEngine:
    def __init__(self, weights, cfg, eos_token_ids=(), max_num_seqs=None, max_num_batched_tokens=None,
                 max_len_cache=None, num_blocks=None, block_size=None, max_waiting=None,
                 admission_reserve_blocks=None, enable_prefix_caching=None, cache=None, settings=None,
                 attention_backend=None, decode_graph=None, merge_gpu_jobs=None, prepare_ahead=None,
                 prefill_graph=None):
        """Startup: everything here is fixed for the life of the engine.
        Every size argument left as None comes from settings (default: config.env, see engine/config.py);
        an argument passed here wins.
        max_len_cache: most K/V positions one request may use (prompt + output - 1). vLLM: max_model_len.
        num_blocks: size of the shared block pool (None = enough for max_num_seqs requests at max_len_cache,
            so nobody is ever preempted; smaller = more requests share less memory, preemption possible).
        admission_reserve_blocks: free blocks kept back when admitting a new request while others run
            (None = max_num_seqs: one block for every running request, the most one decode step can need).
        attention_backend: "auto" | "torch" | "flashinfer" (None = MINI_ENGINE_ATTENTION_BACKEND).
        decode_graph: "auto" | "on" | "off" (None = MINI_ENGINE_DECODE_GRAPH): record the decode step now, replay it later.
        prefill_graph: "auto" | "on" | "off" (None = MINI_ENGINE_PREFILL_GRAPH): the same for steps with a prefill.
        merge_gpu_jobs: "auto" | "on" | "off" (None = MINI_ENGINE_MERGE_GPU_JOBS): join each layer's small operations.
        prepare_ahead: "auto" | "on" | "off" (None = MINI_ENGINE_PREPARE_AHEAD): launch the next decode step before
        this one's tokens are read, so the GPU does not wait for Python. Needs recorded decode steps.
        The engine runs where the weights are: the KV cache is made on the same device.
        cache: an existing BlockPool to use (its sizes then win); None = make one."""
        settings = load_settings() if settings is None else settings
        pick = lambda passed, from_settings: from_settings if passed is None else passed
        max_num_seqs = pick(max_num_seqs, settings.max_num_seqs)
        max_num_batched_tokens = pick(max_num_batched_tokens, settings.max_num_batched_tokens)
        max_len_cache = pick(max_len_cache, settings.max_len_cache)
        num_blocks = pick(num_blocks, settings.num_blocks)                       # may stay None = auto
        block_size = pick(block_size, settings.block_size)
        max_waiting = pick(max_waiting, settings.max_waiting)
        admission_reserve_blocks = pick(admission_reserve_blocks, settings.admission_reserve_blocks)  # None = auto
        enable_prefix_caching = pick(enable_prefix_caching, settings.enable_prefix_caching)
        if max_num_batched_tokens < max_num_seqs:
            raise ValueError("max_num_batched_tokens must be >= max_num_seqs "
                             "(each running request needs at least 1 token per step)")
        attention_backend = pick(attention_backend, settings.attention_backend)
        self.device = weights["model.embed_tokens.weight"].device
        if cache is None:
            dtype = weights["model.embed_tokens.weight"].dtype
            if num_blocks is None:
                cache = BlockPool.for_requests(cfg, max_num_seqs, max_len_cache, block_size, dtype,
                                               enable_prefix_caching, self.device)
            else:
                cache = BlockPool(cfg, num_blocks, max_len_cache, block_size, dtype, enable_prefix_caching,
                                  self.device)
        if cache.device != self.device:
            raise ValueError(f"the KV cache is on {cache.device} but the weights are on {self.device}")
        max_positions = weights["rope.cos_table"].shape[0]                   # positions the model supports
        if cache.max_len_cache > max_positions:
            raise ValueError(f"max_len_cache ({cache.max_len_cache}) is longer than the model supports "
                             f"({max_positions} positions)")
        if cache.blocks_needed(cache.max_len_cache) > cache.num_blocks:
            raise ValueError(f"the pool ({cache.num_blocks} blocks) cannot hold even one request of "
                             f"max_len_cache ({cache.max_len_cache}) positions")
        self.weights, self.cfg, self.cache = weights, cfg, cache
        self.attention_backend = make_attention_backend(attention_backend, cfg, cache)
        self.max_num_seqs, self.max_num_batched_tokens = max_num_seqs, max_num_batched_tokens
        self.batch = InputBatch(max_reqs=max_num_seqs, max_len_inp=cache.max_len_cache + 1,   # +1: final token never cached
                                max_blocks_per_req=cache.max_blocks_per_req, block_size=cache.block_size)
        reserve = max_num_seqs if admission_reserve_blocks is None else admission_reserve_blocks
        self.scheduler = Scheduler(cache, self.batch, max_num_seqs, max_num_batched_tokens, max_waiting, reserve)
        self.eos_token_ids = set(eos_token_ids)
        self.merged_layer = make_merged_layer(pick(merge_gpu_jobs, settings.merge_gpu_jobs), cfg, self.device)
        self.decode_graphs = make_decode_graphs(pick(decode_graph, settings.decode_graph), weights, cfg, cache,
                                                self.attention_backend, max_num_seqs, self.merged_layer)      # None = not used
        self.prefill_graphs = make_prefill_graphs(pick(prefill_graph, settings.prefill_graph), weights, cfg, cache,
                                                  max_num_seqs, max_num_batched_tokens, self.decode_graphs,
                                                  self.merged_layer)                          # None = not used
        if self.merged_layer is not None:                       # after the recordings: they get the version made for them
            self.merged_layer.compile_ahead(weights)
        prepare_ahead = pick(prepare_ahead, settings.prepare_ahead)
        if prepare_ahead == "on" and self.decode_graphs is None:
            raise ValueError("MINI_ENGINE_PREPARE_AHEAD=on needs recorded decode steps (MINI_ENGINE_DECODE_GRAPH)")
        self.prepare_ahead = prepare_ahead != OFF and self.decode_graphs is not None
        self.launched = None                     # a LaunchedStep the GPU runs while the caller has the previous tokens
        self.last_num_tokens_to_run_of_req = {}  # the most recent step's plan (for tests and stats)
        self.last_num_scheduled_tokens = 0       # tokens in the most recent step

    def add_request(self, request_id, prompt_token_ids, params, cache_salt=None):
        """Check what came from the user (ValueError), fill in max_tokens if it is None, then queue the request.
        cache_salt: requests share prefix-cache blocks only with requests that have the same salt (None = the
        shared default). Meant to be set per user or tenant by the layer that knows who sent the request
        (later: the server, from the API key), so one tenant cannot detect another's cached prompts by timing."""
        if not isinstance(params, SamplingParams):
            raise ValueError("params must be a SamplingParams")
        prompt = list(prompt_token_ids)
        if not prompt:
            raise ValueError("empty prompt")
        room_for_output = self.cache.max_len_cache - len(prompt) + 1        # the final token is never cached
        if room_for_output < 1:
            raise ValueError(f"prompt ({len(prompt)} tokens) fills max_len_cache ({self.cache.max_len_cache})")
        if params.max_tokens is None:
            # a copy: the caller may share one SamplingParams between prompts of different lengths
            resolved_params = dataclasses.replace(params, max_tokens=room_for_output)
        elif params.max_tokens > room_for_output:
            raise ValueError(f"prompt ({len(prompt)}) + max_tokens ({params.max_tokens}) is longer than "
                             f"max_len_cache ({self.cache.max_len_cache} positions): at most "
                             f"{room_for_output} new tokens fit")
        else:
            resolved_params = params
        # (any prompt length fits the token budget: a long one is fed in chunks over several steps)
        # (fits the pool: checked once at startup, max_len_cache positions always fit)
        self.scheduler.add_request(Request(request_id, prompt, resolved_params, cache_salt=cache_salt,
                                           sampling_device=self.device))

    def abort_request(self, request_id):
        self.scheduler.abort_request(request_id)

    def has_unfinished_requests(self):
        self._drop_launched_step_if_nobody_needs_it()
        return self.scheduler.has_unfinished_requests() or self.launched is not None

    @torch.inference_mode()
    def step(self):
        """One engine step. Returns one RequestOutput per request that produced a token.
        Nothing is returned for a request that only ran a chunk of its prompt (more chunks to come),
        nor for one preempted in this step (it continues after it is admitted again).

        With prepare_ahead, the next decode step is launched before this one's tokens are read:
            Python:  launch 1 | launch 2, read 1 | launch 3, read 2 | ...
            GPU:              | step 1           | step 2           | ...      <- no gap between steps"""
        self._drop_launched_step_if_nobody_needs_it()
        launched = self.launched if self.launched is not None else self._launch_step()
        self.launched = None
        if launched is None:
            return []
        if self._can_launch_ahead(launched):
            self.launched = self._launch_step(previous=launched)
        return self._collect_step(launched)

    # ---------------------------------------------------------------- launching

    def _launch_step(self, previous=None):
        """Plan a step and launch it on the device; the CPU does not wait for the result.
        previous: a LaunchedStep whose tokens are not read yet; this step takes them directly from the device.
        Returns a LaunchedStep, or None when nobody can run."""
        if previous is not None:
            self._release_requests_on_their_last_token(previous)
        # 1. who runs in this step, and with how many tokens
        self.last_num_tokens_to_run_of_req = self.scheduler.schedule()
        self.last_num_scheduled_tokens = sum(self.last_num_tokens_to_run_of_req.values())
        R = self.batch.num_reqs
        if R == 0:
            return None

        # 2. the model. The table and all decisions stay on the CPU; the model and sample() run on self.device
        step_input = self.batch.prepare()
        requests = [self.scheduler.running[request_id] for request_id in self.batch.req_ids[:R]]
        if previous is not None:
            assert self.decode_graphs.can_run(step_input), "only a pure decode step is launched ahead"
            logits = self.decode_graphs.run(step_input, previous.next_ids_on_gpu,
                                            [previous.row_of_request[id(request)] for request in requests])
        else:
            assert bool((step_input.step_inp_tok_ids != UNKNOWN_TOKEN_ID).all()), "a token was used before it was read"
            if self.decode_graphs is not None and self.decode_graphs.can_run(step_input):
                logits = self.decode_graphs.run(step_input)                            # [R, vocab] one launch
            elif self.prefill_graphs is not None and self.prefill_graphs.can_run(step_input):
                logits = self.prefill_graphs.run(step_input)                           # [R, vocab] one launch
            else:
                logits = forward_batch(step_input, self.weights, self.cfg, self.cache, self.attention_backend,
                                       self.merged_layer)                              # [R, vocab]
        samples_token_of_req = step_input.samples_token_of_req                          # [R] False = mid-prompt chunk
        samples_list = samples_token_of_req.tolist()
        # a mid-prompt chunk's draw is thrown away: give it no generator, so a seeded request's random
        # stream is not advanced (its answer then matches a run without chunking)
        generators = [g if takes_token else None for g, takes_token in zip(self.batch.generator[:R], samples_list)]
        next_ids_on_gpu = sample(logits, self.batch.temperature[:R], self.batch.top_k[:R],
                                 self.batch.top_p[:R], generators)                      # [R]

        # 3. the table moves on: the tokens fed count as cached, and the new ones have a place but no value yet
        block_size = self.cache.block_size
        num_full_blocks_before = self.batch.num_tokens_cached_of_req[:R] // block_size  # [R]
        self.batch.mark_launched(samples_token_of_req)
        num_full_blocks = self.batch.num_tokens_cached_of_req[:R] // block_size         # [R]
        generated = self.batch.num_tokens[:R] - self.batch.num_prompt[:R]               # [R] this step's token included
        return LaunchedStep(requests, samples_list, next_ids_on_gpu,
                            position_of_new_token=(self.batch.num_tokens[:R] - 1).tolist(),
                            reaches_max_tokens=(generated >= self.batch.max_new[:R]).tolist(),
                            num_full_blocks=num_full_blocks.tolist(),
                            filled_a_block=(num_full_blocks > num_full_blocks_before).tolist())

    def _can_launch_ahead(self, launched):
        """May the next step start before launched's tokens are read? Only if it is certain to be a plain decode
        step: everybody who stays has 1 token to run, nobody can join, nobody can be preempted."""
        if not self.prepare_ahead or self.decode_graphs is None or not all(launched.samples_token_of_req):
            return False
        num_staying = sum(1 for request, is_last in zip(launched.requests, launched.reaches_max_tokens)
                          if not is_last and self._is_alive(request))
        if num_staying == 0 or (self.scheduler.waiting and num_staying < self.scheduler.max_num_seqs):
            return False
        return self.cache.num_free_blocks >= num_staying               # each needs at most 1 new block

    def _release_requests_on_their_last_token(self, launched):
        """max_tokens is known in advance: these requests leave the table before the next step is planned."""
        for row, request in enumerate(launched.requests):
            if launched.reaches_max_tokens[row] and self._is_alive(request):
                self._cache_blocks_filled_by(launched, row)            # while it still owns them
                self.scheduler.release_request(request.request_id)
        self.batch.condense()

    def _is_alive(self, request):
        """Not finished and not aborted (compares the object: a new request may reuse the ID)."""
        return self.scheduler.requests.get(request.request_id) is request

    def _drop_launched_step_if_nobody_needs_it(self):
        """Everybody in the step launched ahead has left (end token or abort): its tokens are not wanted."""
        if self.launched is not None and not any(self._is_alive(request) for request in self.launched.requests):
            self.launched = None

    # ---------------------------------------------------------------- collecting

    def _collect_step(self, launched):
        """Wait for the step's tokens, store them, and finish the requests that are done -> [RequestOutput].
        Rows may have moved since the launch (another step was planned in between), so requests are found by ID."""
        next_ids_list = launched.wait_for_token_ids()                                   # the CPU waits here
        rows, positions, token_ids, outputs, finished = [], [], [], [], []
        for step_row, (request, token_id) in enumerate(zip(launched.requests, next_ids_list)):
            if not self._is_alive(request):
                continue                                            # left meanwhile: its extra token is thrown away
            is_running = request.request_id in self.scheduler.running                   # False = released
            if is_running:
                self._cache_blocks_filled_by(launched, step_row)    # before anyone finishes
            if not launched.samples_token_of_req[step_row]:
                continue                                            # mid-prompt chunk: no token yet
            request.output_token_ids.append(token_id)
            reason = self._finish_reason(request, token_id, launched.reaches_max_tokens[step_row])
            outputs.append(RequestOutput(request.request_id, token_id, reason is not None, reason))
            if is_running:
                rows.append(self.batch.req_id_to_row[request.request_id])
                positions.append(launched.position_of_new_token[step_row])
                token_ids.append(token_id)
            if reason is not None:
                finished.append((request.request_id, reason, is_running))
        self.batch.store_tokens(rows, positions, token_ids)
        for request_id, reason, is_running in finished:             # usually 0 or 1 per step
            if is_running:
                self.scheduler.finish_request(request_id, reason)
            else:
                self.scheduler.finish_released_request(request_id, reason)
        self.batch.condense()
        return outputs

    def _finish_reason(self, request, token_id, reaches_max_tokens):
        """None = goes on. When several are true: stop, then eos, then length."""
        params = request.params
        if token_id in params.stop_token_ids:
            return "stop"
        if token_id in self.eos_token_ids and not params.ignore_eos:
            return "eos"
        return "length" if reaches_max_tokens else None

    def _cache_blocks_filled_by(self, launched, step_row):
        """Prefix caching: register the blocks this step filled (their tokens were fed, so they are known)."""
        if self.cache.enable_prefix_caching and launched.filled_a_block[step_row]:
            self.scheduler.cache_full_blocks(launched.requests[step_row], launched.num_full_blocks[step_row])


class LaunchedStep:
    """A step the device is still running. R = its requests, in table order at the launch.
        requests               R Request objects
        samples_token_of_req   R bools: False = mid-prompt chunk, its token is meaningless
        next_ids_on_gpu        [R] on the device: the chosen tokens
        position_of_new_token  R ints: where the token goes in its request
        reaches_max_tokens     R bools: this token is the request's last one, whatever it is
        num_full_blocks, filled_a_block   R ints, R bools: full cache blocks after this step; did it fill one"""

    def __init__(self, requests, samples_token_of_req, next_ids_on_gpu, position_of_new_token, reaches_max_tokens,
                 num_full_blocks, filled_a_block):
        self.requests, self.samples_token_of_req = requests, samples_token_of_req
        self.next_ids_on_gpu, self.position_of_new_token = next_ids_on_gpu, position_of_new_token
        self.reaches_max_tokens = reaches_max_tokens
        self.num_full_blocks, self.filled_a_block = num_full_blocks, filled_a_block
        self.row_of_request = {id(request): row for row, request in enumerate(requests)}
        # start the copy back now; it runs right after the step, while the CPU does something else
        if next_ids_on_gpu.is_cuda:
            self.next_ids_on_cpu = torch.empty(len(requests), dtype=torch.long, pin_memory=True)
            self.next_ids_on_cpu.copy_(next_ids_on_gpu, non_blocking=True)
            self.tokens_ready = torch.cuda.Event()
            self.tokens_ready.record()
        else:
            self.next_ids_on_cpu, self.tokens_ready = next_ids_on_gpu, None

    def wait_for_token_ids(self):
        """-> R token IDs. Only R numbers ever come back from the device."""
        if self.tokens_ready is not None:
            self.tokens_ready.synchronize()
        return self.next_ids_on_cpu.tolist()
