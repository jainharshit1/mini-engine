"""Runs before every test file: the tests read tests/test_config.env, never the project's config.env,
and ignore any MINI_ENGINE_* environment variables set in the shell."""
import os
from pathlib import Path
from engine.config import CONFIG_FILE_VARIABLE, KEY_PREFIX

for key in [k for k in os.environ if k.startswith(KEY_PREFIX)]:
    del os.environ[key]
os.environ[CONFIG_FILE_VARIABLE] = str(Path(__file__).parent / "test_config.env")
