from dataclasses import dataclass
import torch

@dataclass
class StepInput:
    """Everything the model needs for one engine step, already flattened."""
    input_ids: torch.Tensor   # [N] new tokens of all scheduled requests
    positions: torch.Tensor   # [N] position of each token within its own request
    slots: list               # [R] KV-cache slot of each request
    starts: list              # [R] tokens of each request already in the cache
    lengths: list             # [R] new tokens of each request this step
    last_rows: torch.Tensor   # [R] index of each request's last new token in the flat list


class InputBatch:
    """Persistent per-request state, one row per running request.
    Between steps, rows 0 .. num_reqs-1 are always filled (no holes)."""

    def __init__(self, max_reqs, max_len):
        self.max_reqs, self.max_len = max_reqs, max_len
        self.token_ids = torch.zeros(max_reqs, max_len, dtype=torch.long)   # prompt + generated tokens
        self.num_tokens = torch.zeros(max_reqs, dtype=torch.long)           # tokens known so far
        self.num_cached = torch.zeros(max_reqs, dtype=torch.long)           # tokens with K/V in the cache
        self.num_prompt = torch.zeros(max_reqs, dtype=torch.long)
        self.max_new = torch.zeros(max_reqs, dtype=torch.long)
        self.slot = torch.zeros(max_reqs, dtype=torch.long)
        self.req_ids = [None] * max_reqs        # owner of each row (None = empty)
        self.req_id_to_row = {}
        self.num_reqs = 0                       # rows 0 .. num_reqs-1 are in use
        self.empty_rows = []                    # holes left by remove(), filled by condense()

    def add(self, req_id, prompt, slot, max_new_tokens):
        n = len(prompt)
        assert self.num_reqs < self.max_reqs, "input batch is full"
        assert req_id not in self.req_id_to_row, f"request {req_id} added twice"
        assert n > 0 and n + max_new_tokens <= self.max_len, "request does not fit in max_len"
        row = self.num_reqs
        self.token_ids[row, :n] = torch.tensor(prompt, dtype=torch.long)
        self.num_tokens[row] = self.num_prompt[row] = n
        self.num_cached[row] = 0
        self.max_new[row] = max_new_tokens
        self.slot[row] = slot
        self.req_ids[row] = req_id
        self.req_id_to_row[req_id] = row
        self.num_reqs += 1

    def prepare(self):
        """Build the flattened model input for every running request (rows 0 .. num_reqs-1)."""
        assert not self.empty_rows, "call condense() before prepare()"
        R = self.num_reqs
        rows = torch.arange(R)
        num_new = self.num_tokens[:R] - self.num_cached[:R]                # [R] prompt or 1
        req_of_token = torch.repeat_interleave(rows, num_new)               # [N] row of each token
        ends = torch.cumsum(num_new, 0)                                     # [R]
        first = ends - num_new                                              # [R] start in flat list
        offset = torch.arange(len(req_of_token)) - first[req_of_token]      # [N] 0, 1, 2... per request
        positions = self.num_cached[req_of_token] + offset                  # [N]
        input_ids = self.token_ids[req_of_token, positions]                 # [N]
        return StepInput(input_ids, positions,
                         self.slot[:R].tolist(), self.num_cached[:R].tolist(),
                         num_new.tolist(), ends - 1)

    def append_tokens(self, next_ids):
        """After a step: everything fed is now cached; store each request's new token."""
        assert not self.empty_rows
        R = self.num_reqs
        self.num_cached[:R] = self.num_tokens[:R]
        self.token_ids[torch.arange(R), self.num_tokens[:R]] = next_ids
        self.num_tokens[:R] += 1

    def remove(self, req_id):
        """Empty the request's row, leaving a hole. Must be followed by condense()."""
        row = self.req_id_to_row.pop(req_id)
        self.req_ids[row] = None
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
        for t in (self.num_tokens, self.num_cached, self.num_prompt, self.max_new, self.slot):
            t[dst] = t[src]
        req_id = self.req_ids[src]
        self.req_ids[dst], self.req_ids[src] = req_id, None
        self.req_id_to_row[req_id] = dst