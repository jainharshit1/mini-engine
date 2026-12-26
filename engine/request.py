import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Hashable, Optional
import torch
from engine.kv_cache import hash_block
from engine.sampling_params import SamplingParams


class RequestStatus(Enum):
    WAITING = "waiting"      # in scheduler.waiting: no KV-cache blocks, not in the InputBatch table
    RUNNING = "running"      # in scheduler.running: owns KV-cache blocks and one table row
    FINISHED = "finished"    # left the engine (finish_reason says why)


@dataclass
class Request:
    """One user request, followed from arrival to finish.
    The InputBatch table only holds RUNNING requests; this object exists the whole time,
    so whatever must survive a preemption (generated tokens, the random generator) lives here."""
    request_id: Hashable
    prompt_token_ids: list                    # token IDs (already tokenized), not text
    params: SamplingParams                    # max_tokens already filled in by LLMEngine.add_request
    arrival_time: float = field(default_factory=time.monotonic)
    status: RequestStatus = RequestStatus.WAITING
    output_token_ids: list = field(default_factory=list)   # grows by 1 every step it runs; kept on preemption
    finish_reason: Optional[str] = None       # "length" | "eos" | "stop" | "abort"
    generator: Optional[torch.Generator] = None   # seeded requests: one random stream for the whole life
    num_preemptions: int = 0                  # how many times it was paused and sent back to waiting
    block_hashes: list = field(default_factory=list)   # prefix caching: hash of every full block so far
    cache_salt: Optional[Hashable] = None     # prefix caching: requests share blocks only if their salts match
                                              # (set per user/tenant by whoever knows who sent the request)

    sampling_device: str = "cpu"              # where the sampler draws this request's random numbers

    def __post_init__(self):
        assert self.params.max_tokens is not None, "LLMEngine.add_request fills in max_tokens"
        if self.generator is None and self.params.seed is not None:
            self.generator = torch.Generator(self.sampling_device).manual_seed(self.params.seed)

    @property
    def num_prompt_tokens(self):
        return len(self.prompt_token_ids)

    @property
    def prompt_and_output_token_ids(self):
        """Everything known so far. After a preemption, all of it is prefilled again (recompute)."""
        return self.prompt_token_ids + self.output_token_ids

    def update_block_hashes(self, block_size):
        """Add the hashes of blocks that became full (prompt at admission, generated tokens later).
        Block i's hash depends on its tokens and on block i-1's hash (a hash chain). Block 0's parent is the
        cache salt, so through the chain every hash of a salted request differs from an unsalted one.
        The salt only changes these names: never the tokens, the K/V or the answer."""
        token_ids = self.prompt_and_output_token_ids
        for index in range(len(self.block_hashes), len(token_ids) // block_size):
            parent_hash = self.block_hashes[-1] if self.block_hashes else self.cache_salt
            self.block_hashes.append(hash_block(parent_hash, token_ids[index * block_size:(index + 1) * block_size]))
        return self.block_hashes

    @property
    def max_cache_positions(self):
        """Most K/V positions this request can ever use: prompt + max_tokens - 1 (the final token is never cached)."""
        return self.num_prompt_tokens + self.params.max_tokens - 1


@dataclass
class RequestOutput:
    """What LLMEngine.step() returns for each running request: its new token this step."""
    request_id: Hashable
    token_id: int
    finished: bool
    finish_reason: Optional[str]
