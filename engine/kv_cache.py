"""Paged KV cache (the PagedAttention idea): one pool of fixed-size blocks shared by all requests,
plus prefix caching (blocks with the same tokens from position 0 are shared between requests).
See architecture_docs/paged_kv_cache.md and architecture_docs/prefix_caching.md."""
import math
from collections import OrderedDict, deque
import torch
from engine.config import load_settings


def hash_block(parent_hash, token_ids):
    """Name of one FULL block: its own tokens plus, through parent_hash, every token before it.
    Two blocks get the same name only if everything from position 0 to their end is the same
    (a hash chain: h0 = hash(None, block 0), h1 = hash(h0, block 1), ...)."""
    return hash((parent_hash, tuple(token_ids)))


class BlockPool:
    """k, v: [num_layers, (num_blocks + 1) * block_size, kv_heads, head_dim]
    One row per cached token position. Rows block*block_size .. block*block_size + block_size-1 form a block.
    A request's positions live in the blocks listed in its block table (the same table for every layer):
        position p -> block block_table[p // block_size], offset p % block_size
                   -> pool row  block_table[p // block_size] * block_size + p % block_size
    The + 1 is the padding block (ID num_blocks): it is never given to a request. Dummy rows of a recorded decode
    step (engine/decode_graph.py) read and write it, so they cannot touch anyone's K/V.
    Blocks are given on demand (the scheduler asks before every step).

    Prefix caching: every full block gets a hash (hash_block). block_id_of_hash finds a cached block,
    ref_count_of_block says how many running requests use it. State of a block:
        ref_count >= 1                 in use (maybe shared)
        ref_count == 0, hash kept      free but cached: reusable by a later request until evicted
        ref_count == 0, no hash        free and empty
    Free blocks live in two lists (option B): empty ones are handed out first; cached ones only when no
    empty block is left, least recently freed first (LRU), and their hash is removed then (eviction).
    The bookkeeping is plain Python on the CPU, also in the GPU version."""

    def __init__(self, cfg, num_blocks, max_len_cache, block_size=None, dtype=None, enable_prefix_caching=None,
                 device=None):
        """block_size / dtype / enable_prefix_caching / device None = MINI_ENGINE_BLOCK_SIZE / MINI_ENGINE_DTYPE /
        MINI_ENGINE_ENABLE_PREFIX_CACHING / MINI_ENGINE_DEVICE from config.env.
        device: where k and v live (the GPU's memory on a GPU); all bookkeeping stays on the CPU."""
        if block_size is None or dtype is None or enable_prefix_caching is None or device is None:
            settings = load_settings()
            block_size = settings.block_size if block_size is None else block_size
            dtype = settings.torch_dtype if dtype is None else dtype
            device = settings.torch_device if device is None else device
            enable_prefix_caching = (settings.enable_prefix_caching if enable_prefix_caching is None
                                     else enable_prefix_caching)
        if num_blocks < 1 or block_size < 1 or max_len_cache < 1:
            raise ValueError("num_blocks, block_size and max_len_cache must be >= 1")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.max_len_cache = max_len_cache                     # most K/V positions one request may use
        self.max_blocks_per_req = math.ceil(max_len_cache / block_size)
        self.enable_prefix_caching = enable_prefix_caching
        self.padding_block_id = num_blocks                     # one extra block that belongs to nobody
        shape = (cfg["num_hidden_layers"], (num_blocks + 1) * block_size, cfg["num_key_value_heads"], cfg["head_dim"])
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.device = self.k.device
        self.block_table_of_req = {}                           # request_id -> list of block IDs (the source of truth)
        self.ref_count_of_block = [0] * num_blocks             # running requests using each block
        self.hash_of_block = [None] * num_blocks               # block ID -> its hash (None = not cached)
        self.block_id_of_hash = {}                             # hash -> block ID, for every cached full block
        self.empty_free_block_ids = deque(range(num_blocks))   # free, no hash: handed out first
        self.cached_free_block_ids = OrderedDict()             # free, hash kept: least recently freed first
        self.num_blocks_hashed_of_req = {}                     # request_id -> how many of its blocks are registered
        self.num_prompt_tokens_queried = 0                     # for the hit rate
        self.num_prompt_tokens_hit = 0

    @classmethod
    def for_requests(cls, cfg, num_requests, max_len_cache, block_size=None, dtype=None, enable_prefix_caching=None,
                     device=None):
        """A pool big enough for num_requests requests that all reach max_len_cache positions
        (then nobody is ever preempted). block_size / dtype / prefix caching / device None = from config.env."""
        block_size = load_settings().block_size if block_size is None else block_size
        num_blocks = num_requests * math.ceil(max_len_cache / block_size)
        return cls(cfg, num_blocks, max_len_cache, block_size, dtype, enable_prefix_caching, device)

    def paged_k_v(self, layer):
        """One layer's K and V seen as blocks: [num_blocks + 1, block_size, kv_heads, head_dim] each.
        The same memory as k[layer], v[layer] (a view, no copy): the layout paged attention kernels read."""
        shape = (self.num_blocks + 1, self.block_size, *self.k.shape[2:])
        return self.k[layer].view(shape), self.v[layer].view(shape)

    # ---------------------------------------------------------------- counting

    @property
    def num_free_blocks(self):
        """Blocks with reference count 0, cached or not (a cached one is evicted when handed out)."""
        return len(self.empty_free_block_ids) + len(self.cached_free_block_ids)

    def blocks_needed(self, num_positions):
        return math.ceil(num_positions / self.block_size)

    def num_free_among(self, block_ids):
        """How many of these (cached) blocks are free now: taking them removes them from the free lists."""
        return sum(1 for block in block_ids if self.ref_count_of_block[block] == 0)

    def num_blocks_returned_if_freed(self, request_id):
        """Blocks that would really become free if this request let go: the ones only it uses
        (shared blocks stay in use by the others)."""
        return sum(1 for block in self.block_table_of_req.get(request_id, ()) if self.ref_count_of_block[block] == 1)

    @property
    def prefix_cache_hit_rate(self):
        return self.num_prompt_tokens_hit / max(1, self.num_prompt_tokens_queried)

    # ---------------------------------------------------------------- prefix caching

    def find_cached_prefix(self, block_hashes, max_num_blocks):
        """Longest run of the request's block hashes, from block 0, that is cached. Looks only, changes nothing.
        max_num_blocks: at most this many (the caller keeps at least 1 token to compute)."""
        if not self.enable_prefix_caching:
            return []
        hit_block_ids = []
        for block_hash in block_hashes[:max_num_blocks]:
            block = self.block_id_of_hash.get(block_hash)
            if block is None:
                break                                          # first miss: the shared prefix ends here
            hit_block_ids.append(block)
        return hit_block_ids

    def cache_full_blocks(self, request_id, block_hashes, num_full_blocks):
        """Register the request's blocks 0 .. num_full_blocks-1 (all their positions are written) under their
        hashes, so later requests can find them. Blocks registered before are skipped. If another block
        already holds the same hash (two requests computed the same prefix at the same time), this one stays
        unregistered: it is a duplicate and becomes an empty block when freed."""
        if not self.enable_prefix_caching:
            return
        table = self.block_table_of_req[request_id]
        start = self.num_blocks_hashed_of_req.get(request_id, 0)
        for index in range(start, num_full_blocks):
            block, block_hash = table[index], block_hashes[index]
            if self.hash_of_block[block] is None and block_hash not in self.block_id_of_hash:
                self.hash_of_block[block] = block_hash
                self.block_id_of_hash[block_hash] = block
        self.num_blocks_hashed_of_req[request_id] = max(start, num_full_blocks)

    # ---------------------------------------------------------------- giving and taking blocks

    def allocate_blocks(self, request_id, num_positions, cached_block_ids=()):
        """Make sure the request's block table covers positions 0 .. num_positions-1.
        cached_block_ids (only for a new request): blocks found by find_cached_prefix; they go first in its
        table and their reference count goes up. Returns the block IDs added now (cached ones included;
        [] if it already had enough), or None if the pool does not have enough free blocks
        (then nothing changes and the caller decides what to do)."""
        assert num_positions <= self.max_len_cache, f"{num_positions} positions > max_len_cache {self.max_len_cache}"
        table = self.block_table_of_req.get(request_id, [])
        assert not (cached_block_ids and table), "cached blocks only for a request that holds none yet"
        missing = self.blocks_needed(num_positions) - len(table) - len(cached_block_ids)
        if missing <= 0 and not cached_block_ids:
            return []
        if max(missing, 0) + self.num_free_among(cached_block_ids) > self.num_free_blocks:
            return None
        for block in cached_block_ids:                         # take the hits (leave the free list if unused)
            if self.ref_count_of_block[block] == 0:
                del self.cached_free_block_ids[block]
            self.ref_count_of_block[block] += 1
        new_block_ids = [self._take_free_block() for _ in range(max(missing, 0))]
        for block in new_block_ids:
            self.ref_count_of_block[block] = 1
        added = list(cached_block_ids) + new_block_ids
        self.block_table_of_req[request_id] = table + added
        if cached_block_ids:
            self.num_blocks_hashed_of_req[request_id] = len(cached_block_ids)
        return added

    def _take_free_block(self):
        """An empty free block if there is one; otherwise evict the least recently freed cached block."""
        if self.empty_free_block_ids:
            return self.empty_free_block_ids.popleft()
        block, _ = self.cached_free_block_ids.popitem(last=False)
        del self.block_id_of_hash[self.hash_of_block[block]]   # eviction: nobody can find it any more
        self.hash_of_block[block] = None
        return block

    def free_blocks(self, request_id):
        """The request lets go of its blocks (finish, abort or preemption): reference count -1 each.
        Blocks reaching 0 become free; cached ones keep their hash (reusable until evicted). The last block
        is freed first, so a request's own tail is evicted before its (more shareable) beginning."""
        assert request_id in self.block_table_of_req, f"request {request_id!r} owns no blocks (double free?)"
        for block in reversed(self.block_table_of_req.pop(request_id)):
            self.ref_count_of_block[block] -= 1
            if self.ref_count_of_block[block] == 0:
                if self.hash_of_block[block] is None:
                    self.empty_free_block_ids.append(block)
                else:
                    self.cached_free_block_ids[block] = None   # added at the end = most recently freed
        self.num_blocks_hashed_of_req.pop(request_id, None)

    def nbytes(self):
        return self.k.numel() * self.k.element_size() * 2
