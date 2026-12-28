"""engine/config.py: reading config.env, environment-variable overrides, bad values."""
import pytest
import torch
from engine.config import ROOT, DEFAULT_CONFIG_FILE, load_settings, read_env_file

LINES = """# a comment
MINI_ENGINE_MODEL_DIR=Qwen3-0.6B
MINI_ENGINE_DTYPE=bfloat16
MINI_ENGINE_DEVICE=cpu
MINI_ENGINE_ATTENTION_BACKEND=torch
MINI_ENGINE_DECODE_GRAPH=off
MINI_ENGINE_PREFILL_GRAPH=auto
MINI_ENGINE_MERGE_GPU_JOBS=auto
MINI_ENGINE_PREPARE_AHEAD=on
MINI_ENGINE_MAX_NUM_SEQS=4          # an inline comment
MINI_ENGINE_MAX_NUM_BATCHED_TOKENS=128
MINI_ENGINE_MAX_WAITING=10
MINI_ENGINE_MAX_LEN_CACHE="512"

MINI_ENGINE_BLOCK_SIZE=32
MINI_ENGINE_NUM_BLOCKS=auto
MINI_ENGINE_ADMISSION_RESERVE_BLOCKS=2
MINI_ENGINE_ENABLE_PREFIX_CACHING=no
MINI_ENGINE_NUM_THREADS=AUTO
MINI_ENGINE_ENGINE_PROCESS=on
MINI_ENGINE_HOST=127.0.0.1
MINI_ENGINE_PORT=8000
MINI_ENGINE_API_KEYS_FILE=none
"""


def write(tmp_path, text):
    path = tmp_path / "settings.env"
    path.write_text(text, encoding="utf-8")
    return path


def test_reads_every_setting(tmp_path):
    s = load_settings(write(tmp_path, LINES), environ={})
    assert s.model_dir == ROOT / "Qwen3-0.6B"                       # relative -> inside the project folder
    assert (s.dtype, s.torch_dtype) == ("bfloat16", torch.bfloat16)
    assert (s.device, s.torch_device, s.attention_backend) == ("cpu", torch.device("cpu"), "torch")
    assert (s.decode_graph, s.prefill_graph, s.merge_gpu_jobs, s.prepare_ahead, s.engine_process) == ("off", "auto", "auto", "on", "on")
    assert (s.max_num_seqs, s.max_num_batched_tokens, s.max_waiting, s.max_len_cache) == (4, 128, 10, 512)
    assert (s.block_size, s.num_blocks, s.admission_reserve_blocks, s.num_threads) == (32, None, 2, None)
    assert s.enable_prefix_caching is False
    assert (s.host, s.port, s.api_keys_file) == ("127.0.0.1", 8000, None)


def test_environment_variable_wins_over_the_file(tmp_path):
    s = load_settings(write(tmp_path, LINES), environ={"MINI_ENGINE_MAX_NUM_SEQS": "16", "MINI_ENGINE_NUM_BLOCKS": "99"})
    assert (s.max_num_seqs, s.num_blocks) == (16, 99)


@pytest.mark.parametrize("old, new", [
    ("MINI_ENGINE_MAX_NUM_SEQS=4", "MINI_ENGINE_MAX_NUM_SEQS=four"),     # not a number
    ("MINI_ENGINE_MAX_NUM_SEQS=4", "MINI_ENGINE_MAX_NUM_SEQS=0"),        # must be >= 1
    ("MINI_ENGINE_MAX_NUM_SEQS=4", "MINI_ENGINE_MAX_NUM_SEQS=auto"),     # this one has no auto
    ("MINI_ENGINE_DTYPE=bfloat16", "MINI_ENGINE_DTYPE=fp32"),           # unknown precision name
    ("MINI_ENGINE_PORT=8000", "MINI_ENGINE_PORT=70000"),               # no such port
    ("MINI_ENGINE_API_KEYS_FILE=none", "MINI_ENGINE_API_KEYS_FILE=missing.env"),
    ("MINI_ENGINE_DEVICE=cpu", "MINI_ENGINE_DEVICE=gpu"),               # the name is cuda
    ("MINI_ENGINE_ATTENTION_BACKEND=torch", "MINI_ENGINE_ATTENTION_BACKEND=fast"),
    ("MINI_ENGINE_DECODE_GRAPH=off", "MINI_ENGINE_DECODE_GRAPH=maybe"),
    ("MINI_ENGINE_BLOCK_SIZE=32", "MINI_ENGINE_BLOCKSIZE=32"),          # misspelled key
    ("MINI_ENGINE_BLOCK_SIZE=32", ""),                                    # missing key
    ("MINI_ENGINE_BLOCK_SIZE=32", "MINI_ENGINE_BLOCK_SIZE 32"),          # no '='
    ("MINI_ENGINE_ENABLE_PREFIX_CACHING=no", "MINI_ENGINE_ENABLE_PREFIX_CACHING=maybe"),   # not true/false
])
def test_bad_settings_are_rejected(tmp_path, old, new):
    with pytest.raises(ValueError):
        load_settings(write(tmp_path, LINES.replace(old, new)), environ={})


@pytest.mark.parametrize("has_gpu, has_bf16, device, dtype", [
    (False, False, "cpu", torch.float32),                             # laptop
    (True, True, "cuda", torch.bfloat16),                             # A5000
    (True, False, "cuda", torch.float16),                             # T4
])
def test_auto_picks_device_and_precision(tmp_path, monkeypatch, has_gpu, has_bf16, device, dtype):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_gpu)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: has_bf16)
    text = LINES.replace("DTYPE=bfloat16", "DTYPE=auto").replace("DEVICE=cpu", "DEVICE=auto")
    s = load_settings(write(tmp_path, text), environ={})
    assert (s.torch_device.type, s.torch_dtype) == (device, dtype)


def test_cuda_without_a_gpu_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    s = load_settings(write(tmp_path, LINES), environ={"MINI_ENGINE_DEVICE": "cuda"})
    with pytest.raises(RuntimeError):
        s.torch_device


def test_project_config_env_is_valid():
    load_settings(DEFAULT_CONFIG_FILE, environ={})                    # the shipped config.env must load
    assert set(read_env_file(DEFAULT_CONFIG_FILE)) == set(read_env_file(ROOT / "tests" / "test_config.env"))
