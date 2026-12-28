"""Project-wide settings, read from config.env in the project root. See architecture_docs/configuration.md.

Priority (highest first):
    1. a command-line flag of a script (e.g. generate.py --max-len-cache 2048)
    2. an environment variable with the same name (e.g. MINI_ENGINE_DTYPE=bfloat16 on Kaggle/Colab)
    3. the line in config.env
An argument passed directly in code (LLMEngine(max_num_seqs=4)) always wins over all three."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import torch

ROOT = Path(__file__).resolve().parents[1]           # the project folder (D:\mini-engine)
DEFAULT_CONFIG_FILE = ROOT / "config.env"
CONFIG_FILE_VARIABLE = "MINI_ENGINE_CONFIG_FILE"     # environment variable naming another settings file (tests use it)
KEY_PREFIX = "MINI_ENGINE_"
AUTO = "auto"
NONE = "none"
OFF = "off"
MAX_PORT = 65535
DEVICE_NAMES = (AUTO, "cpu", "cuda")
ATTENTION_BACKEND_NAMES = (AUTO, "torch", "flashinfer")   # see engine/attention_backends.py
AUTO_ON_OFF = (AUTO, "on", OFF)
TORCH_DTYPE_OF_NAME = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


@dataclass(frozen=True)
class Settings:
    model_dir: Path                          # folder with config.json, model.safetensors, tokenizer
    device: str                              # "auto" | "cpu" | "cuda": where weights, KV cache and the math live
    dtype: str                               # "auto" | "float32" | "bfloat16" | "float16": weights and KV cache
    attention_backend: str                   # "auto" | "torch" | "flashinfer": which attention code runs
    decode_graph: str                        # "auto" | "on" | "off": record the decode step at startup, then replay it
    prefill_graph: str                       # "auto" | "on" | "off": the same for steps that contain a prefill
    merge_gpu_jobs: str                      # "auto" | "on" | "off": join a layer's small operations (torch.compile)
    prepare_ahead: str                       # "auto" | "on" | "off": launch the next decode step before reading this one
    engine_process: str                      # server only, "on" | "off": the engine in a process of its own
    max_num_seqs: int                        # most requests running at once (rows of the InputBatch)
    max_num_batched_tokens: int              # token budget of one step
    max_len_cache: int                       # most K/V positions one request may use (prompt + output - 1)
    num_blocks: Optional[int]                # KV-cache blocks in the pool; None = auto (max_num_seqs full requests)
    block_size: int                          # positions per KV-cache block
    max_waiting: int                         # most new requests allowed to wait
    admission_reserve_blocks: Optional[int]  # free blocks kept back when admitting; None = auto (= max_num_seqs)
    enable_prefix_caching: bool              # share K/V blocks between requests with the same beginning
    num_threads: Optional[int]               # CPU threads for torch; None = auto (torch decides)
    host: str                                # address the server listens on; 127.0.0.1 = this computer only
    port: int
    api_keys_file: Optional[Path]            # file with tenant=key lines; None = no key needed

    @property
    def torch_device(self):
        """auto = the GPU if torch can use one, else the CPU. Nothing else in the project decides this."""
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("MINI_ENGINE_DEVICE=cuda, but this torch cannot use a GPU "
                               "(no NVIDIA GPU, or a CPU-only torch build). Use cpu or auto.")
        if self.device == AUTO:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    @property
    def torch_dtype(self):
        """auto = float32 on the CPU; on a GPU bfloat16 if the hardware has it, else float16 (e.g. T4)."""
        if self.dtype != AUTO:
            return TORCH_DTYPE_OF_NAME[self.dtype]
        if self.torch_device.type == "cpu":
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def _positive_int(key, text):
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"{key} must be a whole number, got {text!r}") from None
    if value < 1:
        raise ValueError(f"{key} must be >= 1, got {value}")
    return value


def _positive_int_or_auto(key, text):
    return None if text.lower() == AUTO else _positive_int(key, text)


def _yes_or_no(key, text):
    if text.lower() in ("true", "yes", "1"):
        return True
    if text.lower() in ("false", "no", "0"):
        return False
    raise ValueError(f"{key} must be true or false, got {text!r}")


def _one_of(allowed_names):
    """A parser for a setting that must be one of a few names."""
    def parse(key, text):
        if text.lower() not in allowed_names:
            raise ValueError(f"{key} must be one of {sorted(allowed_names)}, got {text!r}")
        return text.lower()
    return parse


def _folder(key, text):
    path = Path(text)
    return path if path.is_absolute() else ROOT / path       # relative paths start at the project folder


def _file_or_none(key, text):
    if text.lower() == NONE:
        return None
    path = _folder(key, text)                                # same rule: relative paths start at the project folder
    if not path.is_file():
        raise ValueError(f"{key}: file {path} not found")
    return path


def _host(key, text):
    if not text:
        raise ValueError(f"{key} must not be empty (127.0.0.1 = this computer only)")
    return text


def _port(key, text):
    port = _positive_int(key, text)
    if port > MAX_PORT:
        raise ValueError(f"{key} must be <= {MAX_PORT}, got {port}")
    return port


# key in config.env (without the prefix) -> (Settings field, how to read the text)
PARSER_OF_KEY = {
    "MODEL_DIR": ("model_dir", _folder),
    "DEVICE": ("device", _one_of(DEVICE_NAMES)),
    "DTYPE": ("dtype", _one_of((AUTO, *TORCH_DTYPE_OF_NAME))),
    "ATTENTION_BACKEND": ("attention_backend", _one_of(ATTENTION_BACKEND_NAMES)),
    "DECODE_GRAPH": ("decode_graph", _one_of(AUTO_ON_OFF)),
    "PREFILL_GRAPH": ("prefill_graph", _one_of(AUTO_ON_OFF)),
    "MERGE_GPU_JOBS": ("merge_gpu_jobs", _one_of(AUTO_ON_OFF)),
    "PREPARE_AHEAD": ("prepare_ahead", _one_of(AUTO_ON_OFF)),
    "ENGINE_PROCESS": ("engine_process", _one_of(("on", OFF))),
    "MAX_NUM_SEQS": ("max_num_seqs", _positive_int),
    "MAX_NUM_BATCHED_TOKENS": ("max_num_batched_tokens", _positive_int),
    "MAX_LEN_CACHE": ("max_len_cache", _positive_int),
    "NUM_BLOCKS": ("num_blocks", _positive_int_or_auto),
    "BLOCK_SIZE": ("block_size", _positive_int),
    "MAX_WAITING": ("max_waiting", _positive_int),
    "ADMISSION_RESERVE_BLOCKS": ("admission_reserve_blocks", _positive_int_or_auto),
    "ENABLE_PREFIX_CACHING": ("enable_prefix_caching", _yes_or_no),
    "NUM_THREADS": ("num_threads", _positive_int_or_auto),
    "HOST": ("host", _host),
    "PORT": ("port", _port),
    "API_KEYS_FILE": ("api_keys_file", _file_or_none),
}


def read_env_file(path):
    """KEY=VALUE lines -> dict. Blank lines and # comments are skipped; quotes around a value are removed."""
    text_of_key = {}
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"{path}, line {line_number}: expected KEY=VALUE, got {line!r}")
        key, value = (part.strip() for part in line.split("=", 1))
        text_of_key[key] = value.strip("\"'")
    return text_of_key


def load_settings(config_file=None, environ=None):
    """Read the settings file, apply environment-variable overrides, check every value."""
    environ = os.environ if environ is None else environ
    path = Path(config_file or environ.get(CONFIG_FILE_VARIABLE) or DEFAULT_CONFIG_FILE)
    path = path if path.is_absolute() else ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"settings file {path} not found (copy config.env from the repository)")
    text_of_key = read_env_file(path)
    known_keys = {KEY_PREFIX + name for name in PARSER_OF_KEY}
    unknown = sorted(set(text_of_key) - known_keys)
    if unknown:
        raise ValueError(f"{path}: unknown setting(s) {unknown} (spelling? known: {sorted(known_keys)})")
    values = {}
    for name, (field_name, parse) in PARSER_OF_KEY.items():
        key = KEY_PREFIX + name
        text = environ.get(key, text_of_key.get(key))       # the environment variable wins over the file
        if text is None:
            raise ValueError(f"{path}: setting {key} is missing")
        values[field_name] = parse(key, text.strip())
    return Settings(**values)


def describe_device(device):
    """For printed results: "cpu (8 threads)" or "cuda (Tesla T4)"."""
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device)})"
    return f"cpu ({torch.get_num_threads()} threads)"


def set_torch_threads(settings):
    """Apply num_threads (scripts call this once at startup). None = leave torch's own choice."""
    if settings.num_threads is not None:
        torch.set_num_threads(settings.num_threads)
