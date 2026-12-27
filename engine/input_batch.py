import dataclasses
from dataclasses import dataclass
from functools import cached_property
import torch
from engine.sampling_params import SamplingParams

UNKNOWN_TOKEN_ID = -1          # a sampled token the CPU has not read from the GPU yet


@dataclass
class StepInput:
    """Everything the model needs for one engine step, already flattened.
    Built on the CPU by InputBatch.prepare(); to(device) copies what the model's math reads to the GPU.
    R = requests, N = new tokens, P = blocks in use by all requests together this step."""
    step_inp_tok_ids: torch.Tensor          # [N] token ID of each new token, all scheduled requests one after another
    position_of_token: torch.Tensor         # [N] position of each token within its own request
    cache_slot_of_token: torch.Tensor       # [N] pool row where each new token's K/V is written (vLLM: slot_mapping)
    block_ids: torch.Tensor                 # [P] every request's blocks holding positions 0 .. end-1, one after another
    num_blocks_of_req: torch.Tensor         # [R] how many of block_ids belong to each request
    num_positions_of_req: torch.Tensor      # [R] end = cached + new tokens: positions each request attends to
    block_size: int                         # positions per block
    num_tokens_cached_of_req: list          # [R] tokens of each request already in the cache
    num_new_tokens_of_req: list             # [R] new tokens of each request this step (a whole prompt, a chunk of it, or 1)
    last_token_index_of_req: torch.Tensor  # [R] token index (in this step's flat list) of each request's last new token
    samples_token_of_req: torch.Tensor      # [R] bool: True = this step caches all its known tokens, so its sampled
                                            #     token is real; False = a prompt chunk with more to come (discard it)

    def to(self, device):
        """The same step with the four tensors the model indexes with on `device`.
        The rest stays on the CPU: Python and the attention backend's planning read it there."""
        moved = {name: getattr(self, name).to(device) for name in
                 ("step_inp_tok_ids", "position_of_token", "cache_slot_of_token", "last_token_index_of_req")}
        return dataclasses.replace(self, **moved)

    @property
    def len_last_block_of_req(self):
        """[R] positions used in each request's last block, 1 .. block_size."""
        return self.num_positions_of_req - (self.num_blocks_of_req - 1) * self.block_size

    @cached_property
    def cache_slots_of_req(self):
        """[R] CPU tensors: pool rows of each request's positions 0 .. end-1. Only the torch attention backend
        needs them (a paged kernel reads through block_ids), so they are built only when asked for."""
        offsets_in_block = torch.arange(self.block_size)
        return [(blocks[:, None] * self.block_size + offsets_in_block).flatten()[:end]
                for blocks, end in zip(self.block_ids.split(self.num_blocks_of_req.tolist()),
                                       self.num_positions_of_req.tolist())]


class InputBatch:
    """Persistent per-request state, one row per running request.
    Between steps, rows 0 .. num_reqs-1 are always filled (no holes)."""

    def __init__(self, max_reqs, max_len_inp, max_blocks_per_req, block_size):
        self.max_reqs, self.max_len_inp = max_reqs, max_len_inp   # max_len_inp: most token IDs per request (prompt + generated)
        self.max_blocks_per_req, self.block_size = max_blocks_per_req, block_size
        self.token_ids = torch.zeros(max_reqs, max_len_inp, dtype=torch.long)   # prompt + generated tokens
        self.num_tokens = torch.zeros(max_reqs, dtype=torch.long)           # tokens known so far
        self.num_tokens_cached_of_req = torch.zeros(max_reqs, dtype=torch.long)           # tokens with K/V in the cache
        self.num_tokens_to_run_of_req = torch.zeros(max_reqs, dtype=torch.long)   # tokens fed this step (scheduler sets it;
                                                                                  # default: all uncached tokens)
        self.num_prompt = torch.zeros(max_reqs, dtype=torch.long)
        self.max_new = torch.zeros(max_reqs, dtype=torch.long)
        self.block_table = torch.full((max_reqs, max_blocks_per_req), -1, dtype=torch.long)   # block IDs, -1 = none
        self.num_blocks_of_req = torch.zeros(max_reqs, dtype=torch.long)    # filled entries of each block_table row
        # sampling settings, one per row (from each request's SamplingParams)
        self.temperature = torch.zeros(max_reqs, dtype=torch.float32)       # 0 = greedy
        self.top_p = torch.ones(max_reqs, dtype=torch.float32)              # 1 = off
        self.top_k = torch.zeros(max_reqs, dtype=torch.long)                # 0 = off
        self.ignore_eos = torch.zeros(max_reqs, dtype=torch.bool)
        self.stop_token_ids = [set() for _ in range(max_reqs)]              # Python sets: checked per row
        self.generator = [None] * max_reqs                                  # torch.Generator if seeded
        self.req_ids = [None] * max_reqs        # owner of each row (None = empty)
        self.req_id_to_row = {}
        self.num_reqs = 0                       # rows 0 .. num_reqs-1 are in use
        self.empty_rows = []                    # holes left by remove(), filled by condense()

    def add(self, req_id, token_ids, block_ids, params, num_prompt_tokens=None, generator=None,
            num_tokens_to_run=None, num_tokens_cached=0):
        """token_ids: every token to prefill now. A new request: its prompt. A request coming back after a
            preemption: its prompt + the tokens it already generated (all recomputed in one prefill).
        block_ids: the request's blocks so far (its block table from the BlockPool).
        params: the request's SamplingParams (validated, max_tokens filled in).
        num_prompt_tokens: how many of token_ids are the original prompt (default: all of them);
            the finish check counts generated tokens from there.
        generator: the request's own torch.Generator (kept by the Request across preemptions);
            None + a seed = make a new one here (tests that use InputBatch alone).
        num_tokens_to_run: tokens fed in its first step (chunked prefill: the first chunk); None = all the rest.
        num_tokens_cached: tokens whose K/V is already in its first blocks (prefix caching hit); it starts there."""
        assert isinstance(params, SamplingParams) and params.max_tokens is not None
        assert len(block_ids) <= self.max_blocks_per_req, "too many blocks for one request"
        n = len(token_ids)
        num_prompt_tokens = n if num_prompt_tokens is None else num_prompt_tokens
        assert self.num_reqs < self.max_reqs, "input batch is full"
        assert req_id not in self.req_id_to_row, f"request {req_id} added twice"
        assert 0 < num_prompt_tokens <= n, "token_ids must start with the whole prompt"
        assert 0 <= num_tokens_cached < n, "at least one token must be computed (its logits give the next token)"
        assert num_prompt_tokens + params.max_tokens <= self.max_len_inp, "request does not fit in max_len_inp"
        row = self.num_reqs
        self.token_ids[row, :n] = torch.tensor(token_ids, dtype=torch.long)
        self.num_tokens[row] = n
        self.num_prompt[row] = num_prompt_tokens
        self.num_tokens_cached_of_req[row] = num_tokens_cached
        self.num_tokens_to_run_of_req[row] = n - num_tokens_cached if num_tokens_to_run is None else num_tokens_to_run
        self.max_new[row] = params.max_tokens
        self.block_table[row] = -1
        self.block_table[row, :len(block_ids)] = torch.tensor(block_ids, dtype=torch.long)
        self.num_blocks_of_req[row] = len(block_ids)
        self.temperature[row] = params.temperature
        self.top_p[row] = params.top_p
        self.top_k[row] = params.top_k
        self.ignore_eos[row] = params.ignore_eos
        self.stop_token_ids[row] = set(params.stop_token_ids)
        if generator is None and params.seed is not None:
            generator = torch.Generator().manual_seed(params.seed)
        self.generator[row] = generator
        self.req_ids[row] = req_id
        self.req_id_to_row[req_id] = row
        self.num_reqs += 1

    def prepare(self):
        """Build the flattened model input for every running request (table rows 0 .. num_reqs-1).
        Shapes: [R] = one value per running request, [N] = one value per new token this step."""
        assert not self.empty_rows, "call condense() before prepare()"
        R = self.num_reqs
        input_batch_row_of_req = torch.arange(R)                                    # [R] 0, 1, 2 ...
        num_new_tokens_of_req = self.num_tokens_to_run_of_req[:R]                  # [R] whole prompt, a chunk, or 1
        num_tokens_cached_of_req = self.num_tokens_cached_of_req[:R]                # [R] c: where each request left off
        assert bool((num_new_tokens_of_req >= 1).all()), "every running request runs at least 1 token"
        assert bool((num_tokens_cached_of_req + num_new_tokens_of_req <= self.num_tokens[:R]).all()), \
            "cannot run tokens that are not known yet"
        end_position_of_req = num_tokens_cached_of_req + num_new_tokens_of_req     # [R] c + n: cached after this step
        input_batch_row_of_token = torch.repeat_interleave(input_batch_row_of_req,
                                                           num_new_tokens_of_req)   # [N] table row of each token
        end_token_index_of_req = torch.cumsum(num_new_tokens_of_req, 0)             # [R] one past each request's last token
        first_token_index_of_req = end_token_index_of_req - num_new_tokens_of_req   # [R]
        offset = (torch.arange(len(input_batch_row_of_token))
                  - first_token_index_of_req[input_batch_row_of_token])            # [N] 0, 1, 2... per request
        position_of_token = self.num_tokens_cached_of_req[input_batch_row_of_token] + offset   # [N]
        step_inp_tok_ids = self.token_ids[input_batch_row_of_token, position_of_token]         # [N]

        # where each new token's K/V goes: its block, then its offset inside the block
        block_of_token = self.block_table[input_batch_row_of_token, position_of_token // self.block_size]   # [N]
        assert bool((block_of_token >= 0).all()), "a token's position has no block allocated"
        cache_slot_of_token = block_of_token * self.block_size + position_of_token % self.block_size      # [N]

        # the blocks each request will attend to this step (positions 0 .. end-1), as one flat list
        num_blocks_of_req = (end_position_of_req + self.block_size - 1) // self.block_size            # [R] ceil
        max_blocks = int(num_blocks_of_req.max())
        is_used = torch.arange(max_blocks) < num_blocks_of_req[:, None]                               # [R, max_blocks]
        block_ids = self.block_table[:R, :max_blocks][is_used]                                        # [P] row by row

        return StepInput(step_inp_tok_ids=step_inp_tok_ids, position_of_token=position_of_token,
                         cache_slot_of_token=cache_slot_of_token,
                         block_ids=block_ids, num_blocks_of_req=num_blocks_of_req,
                         num_positions_of_req=end_position_of_req, block_size=self.block_size,
                         num_tokens_cached_of_req=num_tokens_cached_of_req.tolist(),
                         num_new_tokens_of_req=num_new_tokens_of_req.tolist(),
                         last_token_index_of_req=end_token_index_of_req - 1,
                         samples_token_of_req=end_position_of_req == self.num_tokens[:R])

    def append_block_ids(self, req_id, new_block_ids):
        """The scheduler gave a running request more blocks (it reached a new block): copy them into its row."""
        if not new_block_ids:
            return
        row = self.req_id_to_row[req_id]
        start = int(self.num_blocks_of_req[row])
        end = start + len(new_block_ids)
        assert end <= self.max_blocks_per_req, "too many blocks for one request"
        self.block_table[row, start:end] = torch.tensor(new_block_ids, dtype=torch.long)
        self.num_blocks_of_req[row] = end

    def mark_launched(self, samples_token_of_req):
        """A step was launched: its tokens count as cached from now on (c += n), and every request that samples
        (samples_token_of_req [R], from prepare()) gets a place for its new token. The token itself is not known
        yet: the place holds UNKNOWN_TOKEN_ID until store_tokens(). A request in the middle of its prompt gets no
        place: its sampled token is discarded. The default plan for the next step is then 'all uncached tokens'
        (the scheduler overwrites it)."""
        assert not self.empty_rows
        R = self.num_reqs
        self.num_tokens_cached_of_req[:R] += self.num_tokens_to_run_of_req[:R]
        rows = samples_token_of_req.nonzero().flatten()                         # rows that sample
        self.token_ids[rows, self.num_tokens[rows]] = UNKNOWN_TOKEN_ID
        self.num_tokens[rows] += 1
        self.num_tokens_to_run_of_req[:R] = self.num_tokens[:R] - self.num_tokens_cached_of_req[:R]

    def store_tokens(self, rows, positions, token_ids):
        """Write sampled tokens into their places. Three lists: table row, position in the request, token ID."""
        if rows:
            self.token_ids[rows, positions] = torch.tensor(token_ids, dtype=torch.long)

    def append_tokens(self, next_ids, samples_token_of_req=None):
        """Both at once, for a caller that already knows the tokens (samples_token_of_req None = all sample)."""
        if samples_token_of_req is None:
            samples_token_of_req = torch.ones(self.num_reqs, dtype=torch.bool)
        self.mark_launched(samples_token_of_req)
        rows = samples_token_of_req.nonzero().flatten()
        self.store_tokens(rows.tolist(), (self.num_tokens[rows] - 1).tolist(), next_ids[rows].tolist())

    def remove(self, req_id):
        """Empty the request's row, leaving a hole. Must be followed by condense()."""
        row = self.req_id_to_row.pop(req_id)
        self.req_ids[row] = None
        self.stop_token_ids[row], self.generator[row] = set(), None
        self.block_table[row] = -1
        self.num_blocks_of_req[row] = 0
        self.empty_rows.append(row)

    def condense(self):
        """Move the highest filled rows into the holes, so rows 0 .. num_reqs-1 are packed."""
        new_count = self.num_reqs - len(self.empty_rows)
        holes = sorted(r for r in self.empty_rows if r < new_count)   # holes inside the final range
        top = self.num_reqs - 1
        for hole in holes:
            while self.req_ids[top] is None:        # skip empty rows at the top
                top -= 1
            self._move(top, hole)
            top -= 1
        self.empty_rows = []
        self.num_reqs = new_count

    def _move(self, src, dst):
        n = int(self.num_tokens[src])
        self.token_ids[dst, :n] = self.token_ids[src, :n]           # only the real tokens
        for t in (self.num_tokens, self.num_tokens_cached_of_req, self.num_tokens_to_run_of_req, self.num_prompt, self.max_new, self.block_table, self.num_blocks_of_req,
                  self.temperature, self.top_p, self.top_k, self.ignore_eos):
            t[dst] = t[src]                                         # block_table: the whole row moves
        self.stop_token_ids[dst], self.stop_token_ids[src] = self.stop_token_ids[src], set()   # Python-list columns
        self.generator[dst], self.generator[src] = self.generator[src], None
        req_id = self.req_ids[src]
        self.req_ids[dst], self.req_ids[src] = req_id, None
        self.req_id_to_row[req_id] = dst