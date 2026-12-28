"""Start the server. Run from the repo root:
    python scripts/serve.py
Then, from another terminal:   python scripts/ask_server.py "What is a GPU?"
Settings (host, port, API keys, everything about the engine): config.env. See architecture_docs/server.md."""
import sys
import uvicorn
from transformers import AutoTokenizer
from engine.config import OFF, load_settings
from server.app import create_app, load_default_sampling
from server.async_engine import AsyncEngine
from server.auth import check_host_is_safe, load_api_keys
from server.engine_loop import EngineThread
from server.engine_process import EngineProcess, load_engine

GRACE_SECONDS = 5                  # after Ctrl+C: how long running answers may go on before they are cut off


def main():
    settings = load_settings()
    api_keys = load_api_keys(settings.api_keys_file)
    check_host_is_safe(settings.host, api_keys)          # before the slow part, so a mistake shows at once

    tokenizer = AutoTokenizer.from_pretrained(str(settings.model_dir))
    one_process = settings.engine_process == OFF
    async_engine = AsyncEngine(EngineThread(*load_engine()) if one_process else EngineProcess())
    try:
        async_engine.start()                             # waits until the model is loaded
    except RuntimeError as error:
        sys.exit(str(error))
    print(f"{async_engine.engine_host.description}, engine process: {'off' if one_process else 'on'}, "
          f"API key {'needed' if api_keys else 'not needed (this computer only)'}", flush=True)
    app = create_app(async_engine, tokenizer, settings.model_dir.name, api_keys, load_default_sampling(settings.model_dir))
    uvicorn.run(app, host=settings.host, port=settings.port, timeout_graceful_shutdown=GRACE_SECONDS)


if __name__ == "__main__":                               # needed: the engine process imports this file
    main()
