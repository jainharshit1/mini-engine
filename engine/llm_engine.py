"""The engine: add requests at any time, run one step at a time (continuous batching).
See architecture_docs/scheduling.md for the flow diagrams."""
import dataclasses
import torch
from engine.attention_backends import make_attention_backend
from engine.config import load_settings
from engine.decode_graph import make_decode_graphs
from engine.merged_layer import make_merged_layer
from engine.input_batch import InputBatch
from engine.kv_cache import BlockPool
from engine.request import Request, RequestOutput
from engine.sampler import sample
from engine.sampling_params import SamplingParams
from engine.scheduler import Scheduler
from engine.qwen3 import forward_batch

REASON_NAMES = (None, "length", "eos", "stop")     # index = reason code used inside step()


class LLMEngine:
    def __init__(self, weights, cfg, eos_token_ids=(), max_num_seqs=None, max_num_batched_tokens=None,
                 max_len_cache=None, num_blocks=None, block_size=None, max_waiting=None,
                 admission_reserve_blocks=None, enable_prefix_caching=None, cache=None, settings=None,
                 attention_backend=None, decode_graph=None, merge_gpu_jobs=None):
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
        merge_gpu_jobs: "auto" | "on" | "off" (None = MINI_ENGINE_MERGE_GPU_JOBS): join each layer's small operations.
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
        self.eos = torch.tensor(sorted(eos_token_ids) or [-1], dtype=torch.long)   # -1 is never a real token
        self.merged_layer = make_merged_layer(pick(merge_gpu_jobs, settings.merge_gpu_jobs), cfg, self.device)
        self.decode_graphs = make_decode_graphs(pick(decode_graph, settings.decode_graph), weights, cfg, cache,
                                                self.attention_backend, max_num_seqs, self.merged_layer)      # None = not used
        if self.merged_layer is not None:                       # after the recordings: they get the version made for them
            self.merged_layer.compile_ahead(weights)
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
        return self.scheduler.has_unfinished_requests()

    @torch.inference_mode()
    def step(self):
        """One engine step. Returns one RequestOutput per request that produced a token.
        Nothing is returned for a request that only ran a chunk of its prompt (more chunks to come),
        nor for one preempted in this step (it continues after it is admitted again)."""
        # 1. who runs in this step, and with how many tokens
        self.last_num_tokens_to_run_of_req = self.scheduler.schedule()
        self.last_num_scheduled_tokens = sum(self.last_num_tokens_to_run_of_req.values())
        R = self.batch.num_reqs
        if R == 0:
            return []

        # 2. the model. The table and all decisions stay on the CPU; forward_batch and sample run on self.device
        step_input = self.batch.prepare()
        if self.decode_graphs is not None and self.decode_graphs.can_run(step_input):
            logits = self.decode_graphs.run(step_input)                                # [R, vocab] one launch
        else:
            logits = forward_batch(step_input, self.weights, self.cfg, self.cache, self.attention_backend,
                                   self.merged_layer)                                  # [R, vocab]
        samples_token_of_req = step_input.samples_token_of_req                          # [R] False = mid-prompt chunk
        samples_list = samples_token_of_req.tolist()
        # a mid-prompt chunk's draw is thrown away: give it no generator, so a seeded request's random
        # stream is not advanced (its answer then matches a run without chunking)
        generators = [g if takes_token else None for g, takes_token in zip(self.batch.generator[:R], samples_list)]
        next_ids = sample(logits, self.batch.temperature[:R], self.batch.top_k[:R],
                          self.batch.top_p[:R], generators).cpu()   # [R] only R numbers come back; the CPU waits here
        num_full_blocks_before = self.batch.num_tokens_cached_of_req[:R] // self.cache.block_size   # [R]
        self.batch.append_tokens(next_ids, samples_token_of_req)
        if self.cache.enable_prefix_caching:          # register blocks that became full (before anyone finishes)
            filled = (self.batch.num_tokens_cached_of_req[:R] // self.cache.block_size) > num_full_blocks_before
            self.scheduler.cache_full_blocks(filled.nonzero().flatten().tolist())

        # 3. who finished: one tensor decision for all rows. Code: 0 running, 1 length, 2 eos, 3 stop
        #    (written in this order, so stop > eos > length when several are true); mid-prompt rows stay 0
        next_ids_list = next_ids.tolist()                                               # one conversion
        generated = self.batch.num_tokens[:R] - self.batch.num_prompt[:R]
        hit_length = generated >= self.batch.max_new[:R]
        hit_eos = torch.isin(next_ids, self.eos) & ~self.batch.ignore_eos[:R]
        hit_stop = torch.tensor([token_id in stop_ids for token_id, stop_ids
                                 in zip(next_ids_list, self.batch.stop_token_ids[:R])], dtype=torch.bool)
        reason_code = torch.zeros(R, dtype=torch.long)
        reason_code[hit_length] = 1
        reason_code[hit_eos] = 2
        reason_code[hit_stop] = 3
        reason_code[~samples_token_of_req] = 0
        reason_code_list = reason_code.tolist()

        # 4. record the token of every request that produced one (plain Python lists: cheap)
        request_id_of_row = self.batch.req_ids[:R]                 # copy, taken before any row is removed
        outputs = []
        for request_id, token_id, code, takes_token in zip(request_id_of_row, next_ids_list, reason_code_list,
                                                           samples_list):
            if not takes_token:
                continue                                            # mid-prompt chunk: no token yet
            self.scheduler.running[request_id].output_token_ids.append(token_id)
            outputs.append(RequestOutput(request_id, token_id, code != 0, REASON_NAMES[code]))

        # 5. finish only the rows that are done (usually 0 or 1 per step), then pack the table
        for row in reason_code.nonzero().flatten().tolist():
            self.scheduler.finish_request(request_id_of_row[row], REASON_NAMES[reason_code_list[row]])
        self.batch.condense()
        return outputs
