"""Decides, before every step, which requests run and how many tokens each runs.
See architecture_docs/scheduling.md for the flow diagrams and architecture_docs/paged_kv_cache.md for preemption."""
from collections import deque
import torch
from engine.request import Request, RequestStatus


class QueueFullError(Exception):
    """Too many requests waiting: the engine's version of HTTP 429 (try again later)."""


class Scheduler:
    def __init__(self, cache, batch, max_num_seqs, max_num_batched_tokens, max_waiting, admission_reserve_blocks):
        """cache: the BlockPool (paged KV cache). batch: the InputBatch table.
        admission_reserve_blocks: free blocks that must remain after admitting a new request while others
            are running, so the running ones can keep growing without being preempted."""
        assert batch.max_reqs >= max_num_seqs, "InputBatch has fewer rows than max_num_seqs"
        self.cache, self.batch = cache, batch
        self.max_num_seqs = max_num_seqs                    # most requests running at once (rows of the table)
        self.max_num_batched_tokens = max_num_batched_tokens  # token budget of one step
        self.max_waiting = max_waiting                      # most new requests allowed to wait
        self.admission_reserve_blocks = admission_reserve_blocks
        # kept between steps
        self.waiting = deque()      # Requests not running, oldest on the left (preempted ones go back to the left)
        self.running = {}           # request_id -> Request, in admission order (oldest first, newest last)
        self.requests = {}          # request_id -> Request, every unfinished one (waiting + running)
        self.num_preemptions_total = 0                      # for tests and stats

    def add_request(self, request):
        """Put a new request at the back of the queue (the engine already checked its contents)."""
        assert isinstance(request, Request)
        if request.request_id in self.requests:
            raise ValueError(f"request id {request.request_id!r} is already in use")
        if len(self.waiting) >= self.max_waiting:
            raise QueueFullError(f"{len(self.waiting)} requests already waiting (max_waiting={self.max_waiting})")
        self.waiting.append(request)
        self.requests[request.request_id] = request

    # ---------------------------------------------------------------- the plan of one step

    def schedule(self):
        """Run once at the start of every step. Returns this step's plan:
        num_tokens_to_run_of_req = {request_id: number of tokens it runs in this step}.
        Phase 1: every running request gets its tokens for this step (1 when decoding; a prompt chunk while
                 prefilling: chunked prefill) and the blocks for them; if the pool is short, the newest running
                 requests are preempted (possibly the one that needed the block).
        Phase 2: only if nobody was preempted, admit waiting requests (oldest first) while they fit; a new
                 request whose prompt is longer than the budget left starts with a first chunk."""
        num_tokens_to_run_of_req, preempted = self._grow_running_requests()
        if preempted:
            self.batch.condense()          # fill the holes the preempted rows left
        else:
            self._admit_waiting_requests(num_tokens_to_run_of_req)
        return num_tokens_to_run_of_req

    def _grow_running_requests(self):
        """Phase 1. Shapes: [R] = one value per running request, oldest first."""
        running_ids_oldest_first = list(self.running)
        R = len(running_ids_oldest_first)
        if R == 0:
            return {}, []
        batch_rows_oldest_first = torch.tensor([self.batch.req_id_to_row[i] for i in running_ids_oldest_first])
        num_tokens_cached_of_req = self.batch.num_tokens_cached_of_req[batch_rows_oldest_first]       # [R] c
        num_tokens_left_of_req = self.batch.num_tokens[batch_rows_oldest_first] - num_tokens_cached_of_req  # [R] 1 = decoding
        num_new_tokens_of_req = self._split_token_budget(num_tokens_left_of_req, self.max_num_batched_tokens)  # [R] n
        num_blocks_held_of_req = self.batch.num_blocks_of_req[batch_rows_oldest_first]               # [R] h
        num_positions_after_step = num_tokens_cached_of_req + num_new_tokens_of_req                  # [R] c + n
        block_size = self.cache.block_size
        num_new_blocks_of_req = ((num_positions_after_step + block_size - 1) // block_size
                                 - num_blocks_held_of_req).clamp(min=0)                            # [R] u

        if int(num_new_blocks_of_req.sum()) <= self.cache.num_free_blocks:
            num_survivors = R                                   # usual case: nobody is preempted
        else:
            # a victim gives back only the blocks nobody else uses (shared prefix blocks stay in use)
            num_blocks_returned_of_req = torch.tensor(
                [self.cache.num_blocks_returned_if_freed(i) for i in running_ids_oldest_first])
            num_survivors = self._num_requests_that_fit(num_new_blocks_of_req, num_blocks_returned_of_req)
        preempted = []
        for request_id in reversed(running_ids_oldest_first[num_survivors:]):    # newest first
            preempted.append(self._preempt(request_id))

        # the survivors now fit: give blocks only to those that reach a new block (about 1 in 16 per step)
        positions_list = num_positions_after_step.tolist()
        for index in num_new_blocks_of_req[:num_survivors].nonzero().flatten().tolist():
            request_id = running_ids_oldest_first[index]
            new_block_ids = self.cache.allocate_blocks(request_id, positions_list[index])
            assert new_block_ids is not None, "survivors were checked to fit"
            self.batch.append_block_ids(request_id, new_block_ids)
        self.batch.num_tokens_to_run_of_req[batch_rows_oldest_first[:num_survivors]] = num_new_tokens_of_req[:num_survivors]
        num_new_list = num_new_tokens_of_req.tolist()
        num_tokens_to_run_of_req = {running_ids_oldest_first[i]: num_new_list[i] for i in range(num_survivors)}
        return num_tokens_to_run_of_req, preempted

    @staticmethod
    def _split_token_budget(num_tokens_left_of_req, token_budget):
        """How many tokens each running request (oldest first) runs this step. [R] -> [R].
        Every request runs at least 1 token, so decoding requests never stall behind a long prompt
        (budget >= max_num_seqs >= R is checked at startup). The rest of the budget goes to requests still
        in their prompt, oldest first: request i gets what it still needs, but only from what the older
        ones left over.  extra_i = clamp(extra_budget - (extra wanted by the older ones), 0, extra wanted by i)"""
        R = len(num_tokens_left_of_req)
        extra_wanted_of_req = num_tokens_left_of_req - 1                       # [R] 0 for a decoding request
        extra_budget = token_budget - R
        assert extra_budget >= 0, "token budget smaller than the number of running requests"
        extra_wanted_by_older = torch.cumsum(extra_wanted_of_req, 0) - extra_wanted_of_req          # [R]
        extra_given_of_req = (extra_budget - extra_wanted_by_older).clamp(min=0).minimum(extra_wanted_of_req)
        return 1 + extra_given_of_req

    def _num_requests_that_fit(self, num_new_blocks_of_req, num_blocks_returned_of_req):
        """How many of the oldest running requests can run this step. The newest ones are preempted first,
        so the survivors are always the oldest m. Pick the largest m with
            blocks the first m need  <=  free blocks + blocks the other R - m give back
        (a victim gives back only blocks with reference count 1; a block shared by two victims is not
        counted, so this can preempt one request more than needed, never fewer)."""
        R = len(num_new_blocks_of_req)
        num_free = self.cache.num_free_blocks
        if int(num_new_blocks_of_req.sum()) <= num_free:
            return R                                                     # usual case: nobody is preempted
        zero = torch.zeros(1, dtype=torch.long)
        blocks_needed_if_m_run = torch.cat([zero, torch.cumsum(num_new_blocks_of_req, 0)])          # [R+1]
        blocks_returned_if_m_run = torch.cat([torch.flip(torch.cumsum(torch.flip(num_blocks_returned_of_req, [0]), 0), [0]),
                                              zero])                                                  # [R+1]
        fits = blocks_needed_if_m_run <= num_free + blocks_returned_if_m_run                         # [R+1], True for m = 0 .. best
        return int(fits.nonzero().max())

    def _preempt(self, request_id):
        """Pause a running request: free its blocks and its table row, keep its tokens, put it at the FRONT
        of the queue. Its K/V is recomputed when it is admitted again (one prefill of prompt + outputs).
        Victims are taken newest first, so pushing each to the front leaves the oldest at the front."""
        req = self.running.pop(request_id)
        self.cache.free_blocks(request_id)
        self.batch.remove(request_id)               # leaves a hole; schedule() condenses
        req.status = RequestStatus.WAITING
        req.num_preemptions += 1
        self.num_preemptions_total += 1
        self.waiting.appendleft(req)
        return req

    def _admit_waiting_requests(self, num_tokens_to_run_of_req):
        """Phase 2: admit from the front of the queue while the request fits; stop at the first one
        that does not (first come, first served). Adds the admitted requests to the plan.
        A prompt longer than the budget left is admitted with a first chunk; the rest follows in later
        steps (phase 1). Blocks are needed only for the chunk.
        Prefix caching: the longest cached prefix (whole blocks, at most L - 1 tokens) is reused, so the
        request starts at c = hit tokens and only the rest is prefilled."""
        budget = self.max_num_batched_tokens - sum(num_tokens_to_run_of_req.values())
        while self.waiting and budget >= 1:
            req = self.waiting[0]                                   # look only, do not remove yet
            if len(self.running) >= self.max_num_seqs:
                break                                               # no free table row
            token_ids = req.prompt_and_output_token_ids             # prompt, or prompt + outputs after a preemption
            block_size = self.cache.block_size
            hit_block_ids = self.cache.find_cached_prefix(req.update_block_hashes(block_size),
                                                          max_num_blocks=(len(token_ids) - 1) // block_size)
            num_tokens_hit = len(hit_block_ids) * block_size
            num_first_chunk = min(len(token_ids) - num_tokens_hit, budget)
            num_blocks = (self.cache.blocks_needed(num_tokens_hit + num_first_chunk) - len(hit_block_ids)
                          + self.cache.num_free_among(hit_block_ids))   # unused hits leave the free list too
            if self.running:
                if num_blocks + self.admission_reserve_blocks > self.cache.num_free_blocks:
                    break                                           # would leave too little room for the running ones
            elif num_blocks > self.cache.num_free_blocks:
                break                                               # (only if something outside the engine holds blocks)
            # Nobody running: the reserve protects nobody, so the front request is admitted without it.
            self.waiting.popleft()                                  # admitted: now remove it
            block_ids = self.cache.allocate_blocks(req.request_id, num_tokens_hit + num_first_chunk,
                                                   cached_block_ids=hit_block_ids)
            assert block_ids is not None
            self.cache.num_prompt_tokens_queried += len(token_ids)
            self.cache.num_prompt_tokens_hit += num_tokens_hit
            self.batch.add(req.request_id, token_ids, block_ids, req.params,
                           num_prompt_tokens=req.num_prompt_tokens, generator=req.generator,
                           num_tokens_to_run=num_first_chunk, num_tokens_cached=num_tokens_hit)
            req.status = RequestStatus.RUNNING
            self.running[req.request_id] = req
            num_tokens_to_run_of_req[req.request_id] = num_first_chunk
            budget -= num_first_chunk

    def cache_full_blocks(self, request, num_full_blocks):
        """Prefix caching: register the request's first num_full_blocks blocks, so later requests can reuse them.
        Called when a block became full (about 1 in block_size decode steps) and all its tokens are known."""
        self.cache.cache_full_blocks(request.request_id, request.update_block_hashes(self.cache.block_size), num_full_blocks)

    # ---------------------------------------------------------------- leaving

    def finish_request(self, request_id, reason):
        """A running request is done: give back its blocks and its table row.
        The row becomes a hole; the caller runs batch.condense() once all rows are handled."""
        req = self.running.pop(request_id)
        self.cache.free_blocks(request_id)
        self.batch.remove(request_id)
        req.status, req.finish_reason = RequestStatus.FINISHED, reason
        del self.requests[request_id]
        return req

    def release_request(self, request_id):
        """The request's last token is being computed by a step that is still running (its max_tokens is reached):
        give back its blocks and its table row now, so the next step can be planned without it. It stays in
        self.requests until that token is read. The row becomes a hole; the caller runs batch.condense().
        Reusing the blocks right away is safe: the GPU runs steps in order, so a new owner writes later."""
        self.running.pop(request_id)
        self.cache.free_blocks(request_id)
        self.batch.remove(request_id)

    def finish_released_request(self, request_id, reason):
        """The last token of a released request was read."""
        req = self.requests.pop(request_id)
        req.status, req.finish_reason = RequestStatus.FINISHED, reason

    def abort_request(self, request_id):
        """The caller (later: the server) says this user left. Call between steps."""
        req = self.requests.get(request_id)
        if req is None:
            return                                   # already finished or never added: nothing to do
        if req.status == RequestStatus.WAITING:      # new, or preempted (owns no blocks either way)
            self.waiting.remove(req)
            del self.requests[request_id]
            req.status, req.finish_reason = RequestStatus.FINISHED, "abort"
        elif request_id not in self.running:         # released: only its last token is missing, and nobody wants it
            self.finish_released_request(request_id, "abort")
        else:
            self.finish_request(request_id, "abort")
            self.batch.condense()                    # fill the hole right away

    def has_unfinished_requests(self):
        return bool(self.waiting) or bool(self.running)
