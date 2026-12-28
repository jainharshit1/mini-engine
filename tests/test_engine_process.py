"""The engine in its own process (server/engine_process.py), with the tiny model: real processes and real pipes."""
import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
import pytest
from engine.scheduler import QueueFullError
from server.async_engine import AsyncEngine, EngineStoppedError
from server.engine_process import EngineProcess
from tests.test_server import (LONG, SLOW_STEP_SECONDS, ask_streaming, make_engine, params, question, run_with_async_engine,
                               running_server, tokens_of)

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- what runs in the engine process

def load_tiny():
    return make_engine(), "tiny engine"


def load_slow():
    return make_engine(SLOW_STEP_SECONDS, max_num_seqs=1, max_waiting=1), "slow tiny engine"


def load_broken():
    raise RuntimeError("no such model")


def load_that_fails_later(fail):
    engine = make_engine(SLOW_STEP_SECONDS)
    real_step, num_steps = engine.step, []

    def step():
        num_steps.append(1)
        if len(num_steps) == 5:
            fail()
        return real_step()
    engine.step = step
    return engine, "will fail"


def raise_error():
    raise RuntimeError("secret internal detail")


def load_crashing():
    return load_that_fails_later(raise_error)


def load_dying():
    return load_that_fails_later(lambda: os._exit(1))           # like a crash inside the GPU driver


# ---------------------------------------------------------------- tests

def run_with_process(load, test):
    """Like run_with_async_engine, for an EngineProcess; also checks that the process is gone afterwards."""
    async_engine = AsyncEngine(EngineProcess(load))
    async_engine.start()
    try:
        return asyncio.run(asyncio.wait_for(test(async_engine), timeout=60))
    finally:
        async_engine.shutdown()
        assert not async_engine.engine_host.is_alive() and async_engine.engine_host.process.exitcode is not None


def test_same_tokens_as_in_one_process():
    async def users(async_engine):
        async def user(i):
            await asyncio.sleep(0.003 * i)
            p = params(15 + i) if i % 2 else params(15 + i, temperature=0.9, top_k=10, seed=i)
            return await tokens_of(async_engine, [(i * 7 + j) % 50 for j in range(3 + 5 * i)], p)
        assert async_engine.is_running
        return await asyncio.gather(*(user(i) for i in range(12)))
    assert run_with_process(load_tiny, users) == run_with_async_engine(make_engine(), users)


def test_errors_leaving_and_queue_full():
    async def test(async_engine):
        with pytest.raises(ValueError, match="fills max_len_cache"):
            await async_engine.generate([1] * 500, params())
        first = await async_engine.generate([1, 2], params(LONG))
        assert (await first.__anext__()).request_id == first.request_id          # it runs: the only row is taken
        second = await async_engine.generate([1, 2], params(LONG))               # waits
        with pytest.raises(QueueFullError):
            await async_engine.generate([1, 2], params())
        first.close(), second.close()                                            # their memory must come back
        assert len(await tokens_of(async_engine, [1, 2], params(5))) == 5
        assert not async_engine.stream_of_request
    run_with_process(load_slow, test)


@pytest.mark.parametrize("load", [load_crashing, load_dying])
def test_crash_reaches_every_user_and_later_ones(load):
    async def test(async_engine):
        results = await asyncio.gather(*(tokens_of(async_engine, [1, 2], params(LONG)) for _ in range(3)),
                                       return_exceptions=True)
        assert all(isinstance(r, EngineStoppedError) and str(r) == "the engine crashed" for r in results), results
        with pytest.raises(EngineStoppedError):
            await async_engine.generate([1], params())
        assert not async_engine.is_running
    run_with_process(load, test)


def test_shutdown_leaves_nobody_waiting():
    async def test(async_engine):
        user = asyncio.ensure_future(tokens_of(async_engine, [1, 2], params(LONG)))
        await asyncio.sleep(0.2)
        await asyncio.to_thread(async_engine.shutdown)
        with pytest.raises(EngineStoppedError, match="shutting down"):
            await user
    run_with_process(load_slow, test)


def test_model_that_cannot_be_loaded():
    host = EngineProcess(load_broken)
    with pytest.raises(RuntimeError, match="could not start"):
        AsyncEngine(host).start()
    assert not host.is_alive()


def test_over_http():
    host = EngineProcess(load_tiny)
    with running_server(host) as client:
        full = client.post("/v1/chat/completions", json=question()).json()
        chunks = ask_streaming(client, question())
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == full["choices"][0]["message"]["content"]
        assert client.post("/v1/chat/completions", json=question(messages=[{"role": "user", "content": "1 " * 300}])).status_code == 400
        assert client.get("/health").status_code == 200
        os.kill(host.process.pid, signal.SIGTERM)
        deadline = time.time() + 10
        while client.get("/health").status_code != 503 and time.time() < deadline:
            time.sleep(0.05)
        assert client.get("/health").status_code == 503
        assert client.post("/v1/chat/completions", json=question()).status_code == 500
    assert not host.is_alive()


SERVER_THAT_WAITS = """
import signal
import time
from server.async_engine import AsyncEngine
from server.engine_process import EngineProcess
from tests.test_engine_process import load_tiny
if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)    # some shells start programs with Ctrl+C switched off
    async_engine = AsyncEngine(EngineProcess(load_tiny))
    async_engine.start()
    print(async_engine.engine_host.process.pid, flush=True)
    time.sleep(60)
"""


def die_while_loading():
    os._exit(1)                                                 # as when the machine runs out of memory


def test_engine_that_dies_while_loading_is_noticed():
    """start() must raise, not wait forever."""
    host, errors = EngineProcess(die_while_loading), []

    def start():
        try:
            host.start(lambda message: None)
        except RuntimeError as error:
            errors.append(error)
    starter = threading.Thread(target=start, daemon=True)
    starter.start()
    starter.join(60)
    assert not starter.is_alive() and len(errors) == 1


def is_running(pid):
    try:
        os.kill(pid, 0)
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"                                     # Z: ended, only its entry in the table is left
    except (ProcessLookupError, FileNotFoundError):
        return False


@pytest.mark.skipif(sys.platform != "linux", reason="reads /proc")
def test_engine_ends_when_the_server_is_killed(tmp_path):
    """Otherwise the GPU's memory would stay taken on a shared machine."""
    script = tmp_path / "server_that_waits.py"
    script.write_text(SERVER_THAT_WAITS)
    server = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True, cwd=ROOT,
                              env={**os.environ, "PYTHONPATH": str(ROOT)})
    engine_pid = int(server.stdout.readline())
    os.kill(engine_pid, signal.SIGINT)                          # Ctrl+C alone does not end it: the server decides
    time.sleep(3)                                               # an unprotected one needs about a second to end
    assert is_running(engine_pid)
    server.kill()                                               # no chance to say goodbye
    server.wait()
    deadline = time.time() + 10
    while is_running(engine_pid) and time.time() < deadline:
        time.sleep(0.05)
    assert not is_running(engine_pid), "the engine process outlived the server"
