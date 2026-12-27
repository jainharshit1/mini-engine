"""Start the server. Run from the repo root:
    python scripts/serve.py
Then, from another terminal:   python scripts/ask_server.py "What is a GPU?"
Settings (host, port, API keys, everything about the engine): config.env. See architecture_docs/server.md."""
import time
import uvicorn
from transformers import AutoTokenizer
from engine.config import describe_device, load_settings, set_torch_threads
from engine.llm_engine import LLMEngine
from engine.qwen3 import load_config, load_eos_ids, load_weights
from engine.sampling_params import SamplingParams
from server.app import create_app, load_default_sampling
from server.async_engine import AsyncEngine
from server.auth import check_host_is_safe, load_api_keys

GRACE_SECONDS = 5                  # after Ctrl+C: how long running answers may go on before they are cut off
WARM_UP_NEW_TOKENS = 2             # one prefill step + one decode step: every GPU kernel is compiled before users come


def main():
    settings = load_settings()
    set_torch_threads(settings)
    api_keys = load_api_keys(settings.api_keys_file)
    check_host_is_safe(settings.host, api_keys)          # before the slow part, so a mistake shows at once

    start = time.perf_counter()
    cfg, weights = load_config(), load_weights()
    tokenizer = AutoTokenizer.from_pretrained(str(settings.model_dir))
    engine = LLMEngine(weights, cfg, eos_token_ids=load_eos_ids())
    engine.add_request("warm-up", tokenizer.encode("Hi"), SamplingParams(temperature=0, max_tokens=WARM_UP_NEW_TOKENS))
    while engine.has_unfinished_requests():
        engine.step()

    model_name = settings.model_dir.name
    app = create_app(AsyncEngine(engine), tokenizer, model_name, api_keys, load_default_sampling(settings.model_dir))
    print(f"{model_name} ready in {time.perf_counter() - start:.1f} s on {describe_device(settings.torch_device)}, "
          f"{settings.torch_dtype}, attention: {engine.attention_backend.name}, "
          f"merged jobs: {'off' if engine.merged_layer is None else 'on'}, "
          f"decode graph: {'off' if engine.decode_graphs is None else 'on'}, "
          f"API key {'needed' if api_keys else 'not needed (this computer only)'}")
    uvicorn.run(app, host=settings.host, port=settings.port, timeout_graceful_shutdown=GRACE_SECONDS)


if __name__ == "__main__":
    main()
