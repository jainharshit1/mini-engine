from dataclasses import dataclass, field
from typing import Optional
import math


@dataclass
class SamplingParams:
    """How one request picks its next token. Checked once, when the request arrives.

    temperature   0 = greedy (always the most likely token); higher = more random
    top_p         keep the smallest set of tokens whose probabilities add up to at least top_p (1.0 = off)
    top_k         keep only the k most likely tokens (0 = off)
    max_tokens    most new tokens to generate. None = no limit of its own: run until EOS/stop or until
                  the request reaches the engine's max_len_cache (LLMEngine.add_request fills in the number)
    seed          fixed random seed for this request (None = not reproducible)
    stop_token_ids  extra token IDs that end the request (besides the model's EOS)
    ignore_eos    keep going after EOS (used for benchmarks)
    """
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    max_tokens: Optional[int] = None
    seed: Optional[int] = None
    stop_token_ids: list = field(default_factory=list)
    ignore_eos: bool = False

    def __post_init__(self):
        # ValueError, not assert: these values come from the user, so bad input is expected
        if not isinstance(self.temperature, (int, float)) or math.isnan(self.temperature) or self.temperature < 0:
            raise ValueError(f"temperature must be a number >= 0, got {self.temperature!r}")
        if not isinstance(self.top_p, (int, float)) or not (0 < self.top_p <= 1):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p!r}")
        if not _is_int(self.top_k) or self.top_k < 0:
            raise ValueError(f"top_k must be an integer >= 0 (0 = off), got {self.top_k!r}")
        if self.max_tokens is not None and (not _is_int(self.max_tokens) or self.max_tokens < 1):
            raise ValueError(f"max_tokens must be an integer >= 1 or None (no limit), got {self.max_tokens!r}")
        if self.seed is not None and not _is_int(self.seed):
            raise ValueError(f"seed must be an integer or None, got {self.seed!r}")
        if not all(_is_int(t) and t >= 0 for t in self.stop_token_ids):
            raise ValueError(f"stop_token_ids must be token IDs (integers >= 0), got {self.stop_token_ids!r}")
        self.temperature, self.top_p = float(self.temperature), float(self.top_p)

    @property
    def is_greedy(self):
        return self.temperature == 0.0


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)
