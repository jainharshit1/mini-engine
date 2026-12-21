import torch

class KVCache:
    """A fixed pool of KV-cache slots. Each running request owns one slot (one row),
    which holds up to max_len tokens of keys and values for every layer."""

    def __init__(self, cfg, num_slots, max_len, dtype=torch.float32):
        shape = (cfg["num_hidden_layers"], num_slots, cfg["num_key_value_heads"],
                 max_len, cfg["head_dim"])
        self.k = torch.zeros(shape, dtype=dtype)    # [layers, slots, kv_heads, max_len, head_dim]
        self.v = torch.zeros(shape, dtype=dtype)
        self.max_len = max_len
        self.free_slots = list(range(num_slots))

    @property
    def num_free(self):
        return len(self.free_slots)

    def allocate(self):
        assert self.free_slots, "no free KV-cache slot"
        return self.free_slots.pop()

    def free(self, slot):
        assert slot not in self.free_slots, f"slot {slot} freed twice"
        self.free_slots.append(slot)

    def nbytes(self):
        return self.k.numel() * self.k.element_size() * 2      # keys + values