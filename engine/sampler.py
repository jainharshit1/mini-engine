"""Batched sampling: one call picks the next token for every running request,
each with its own temperature, top-k, top-p and (optional) random seed.

Inputs are per-request columns of the InputBatch table, sliced to the running rows:
    logits       [R, V]  one row of scores per request
    temperature  [R]     float, 0 = greedy
    top_k        [R]     long,  0 = off
    top_p        [R]     float, 1 = off
    generator    R entries: a torch.Generator (seeded request, on the logits' device) or None
The columns live on the CPU (the InputBatch table); logits may be on a GPU. The yes/no questions about the
columns are answered on the CPU (asking the GPU would make the CPU wait for it), then the columns are copied
to the logits' device, where all the math happens. The copies are non_blocking: an ordinary copy would make the CPU
wait until the GPU has finished everything launched before (engine/llm_engine.py launches the next step early).
The model's scores are 16-bit on a GPU. They are converted to 32-bit first, for every request, as vLLM does: the
probabilities need the precision. The greedy choice does not change, because the conversion is exact.
"""
import torch


def sample(logits, temperature, top_k, top_p, generator):
    """-> next token ID of every request, [R], on the logits' device."""
    logits = logits.float()                                                  # [R, V] 32-bit scores for everything below
    greedy_ids = logits.argmax(dim=-1)                                       # [R]
    is_greedy = temperature == 0                                             # [R]
    if bool(is_greedy.all()):
        return greedy_ids                                                    # fast path: nothing random

    is_greedy = is_greedy.to(logits.device, non_blocking=True)
    temperature = temperature.to(logits.device, non_blocking=True)

    # 1. temperature: divide each row's scores (greedy rows divide by 1; their result is replaced below)
    logits = logits / torch.where(is_greedy, 1.0, temperature)[:, None]
    # 2. top-k and top-p: set the scores of dropped tokens to -inf
    logits = apply_top_k_top_p(logits, top_k, top_p)
    # 3. scores -> probabilities, then draw one token per row
    probs = torch.softmax(logits, dim=-1)                                    # [R, V]
    random_ids = draw_from_probs(probs, generator)                           # [R]
    return torch.where(is_greedy, greedy_ids, random_ids)


def apply_top_k_top_p(logits, top_k, top_p):
    """Drop tokens outside each row's top-k and top-p sets (score -> -inf). One sort serves both."""
    use_top_k, use_top_p = bool((top_k > 0).any()), bool((top_p < 1).any())
    if not (use_top_k or use_top_p):
        return logits
    top_k, top_p = top_k.to(logits.device, non_blocking=True), top_p.to(logits.device, non_blocking=True)
    V = logits.shape[-1]
    sorted_logits, sorted_token_ids = logits.sort(dim=-1)                    # [R, V] ascending: best token is last

    if use_top_k:
        k = torch.where(top_k > 0, top_k, V).clamp(max=V)                    # [R] off -> keep all V
        kth_best_score = sorted_logits.gather(1, (V - k)[:, None])           # [R, 1] score of the k-th best token
        sorted_logits = sorted_logits.masked_fill(sorted_logits < kth_best_score, float("-inf"))

    if use_top_p:
        sorted_probs = torch.softmax(sorted_logits, dim=-1)                  # after top-k
        cumulative = sorted_probs.cumsum(dim=-1)                             # [R, V] from the worst token upward
        drop = cumulative <= (1 - top_p)[:, None]                            # the low tail that adds up to <= 1 - top_p
        drop[:, -1] = False                                                  # always keep the best token
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))

    return torch.empty_like(logits).scatter_(1, sorted_token_ids, sorted_logits)   # back to token order


def draw_from_probs(probs, generator):
    """Pick one token per row with probability probs[row, token].
    Trick (as in vLLM): give every token a random Exponential(1) number e, pick argmax(p / e).
    A token with probability p wins this race with probability exactly p, and it is one batched
    operation with no Python loop over tokens. Seeded rows draw their e's from their own generator,
    so their result does not depend on which other requests share the batch."""
    exp_noise = torch.empty_like(probs)                                      # [R, V]
    unseeded_rows = [row for row, g in enumerate(generator) if g is None]
    if len(unseeded_rows) == len(generator):
        exp_noise.exponential_()
    else:
        if unseeded_rows:
            rows = torch.tensor(unseeded_rows).to(probs.device, non_blocking=True)
            exp_noise[rows] = torch.empty(len(unseeded_rows), probs.shape[-1],
                                                   device=probs.device).exponential_()
        for row, g in enumerate(generator):
            if g is not None:
                exp_noise[row].exponential_(generator=g)
    return (probs / exp_noise).argmax(dim=-1)
