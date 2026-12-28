"""The server package, with the tiny model: AsyncEngine alone, then a real HTTP server on a real port.
The engine runs in a thread here (EngineThread), so the tests can look inside it; tests/test_engine_process.py has
the same server with the engine in its own process."""
import asyncio
import json
import threading
import time
import httpx
import pytest
import uvicorn
from engine.llm_engine import LLMEngine
from engine.sampling_params import SamplingParams
from engine.scheduler import QueueFullError
from server.app import create_app, load_default_sampling
from server.async_engine import AsyncEngine, EngineStoppedError
from server.auth import ApiKeys, check_host_is_safe, load_api_keys
from server.detokenizer import IncrementalDetokenizer
from server.engine_loop import EngineThread
from tests.tiny_model import CFG, make_tiny_weights

MODEL = "tiny"
SLOW_STEP_SECONDS = 0.01        # long enough for a disconnect to arrive while the request is still running
LONG = 200                      # new tokens of a request that is meant to be interrupted


class WordTokenizer:
    """Token 7 <-> "7 ". The text shows exactly which tokens came out."""
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        return ("9 " if enable_thinking else "") + " ".join(m["content"] for m in messages)

    def encode(self, text):
        return [int(word) for word in text.split()]

    def decode(self, token_ids, skip_special_tokens):
        return "".join(f"{token_id} " for token_id in token_ids)


class ByteTokenizer:
    """One token per byte, so every emoji and every Hindi letter is split over several tokens."""
    def decode(self, token_ids, skip_special_tokens):
        return bytes(token_ids).decode("utf-8", errors="replace")


def make_engine(step_seconds=0, **sizes):
    sizes = {"max_num_seqs": 4, "max_num_batched_tokens": 64, "max_len_cache": 240, "block_size": 8, **sizes}
    engine = LLMEngine(make_tiny_weights(), CFG, **sizes)
    if step_seconds:
        real_step = engine.step
        engine.step = lambda: (time.sleep(step_seconds), real_step())[1]
    return engine


def params(max_tokens=20, **kwargs):
    return SamplingParams(**{"temperature": 0, "max_tokens": max_tokens, "ignore_eos": True, **kwargs})


def run_with_async_engine(engine, test):
    """Run `await test(async_engine)` and always stop the engine thread."""
    async_engine = AsyncEngine(EngineThread(engine))
    async_engine.start()
    try:
        return asyncio.run(asyncio.wait_for(test(async_engine), timeout=30))
    finally:
        async_engine.shutdown()
        assert not async_engine.engine_host.is_alive()


async def tokens_of(async_engine, prompt, request_params, salt=None):
    stream = await async_engine.generate(prompt, request_params, salt)
    return [output.token_id async for output in stream]


def everything_is_free(engine, seconds=5):
    """Wait until no request is left and every block is back in the pool."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        if not engine.scheduler.requests and engine.cache.num_free_blocks == engine.cache.num_blocks:
            return True
        time.sleep(0.01)
    return False


# ---------------------------------------------------------------- AsyncEngine

def test_many_users_get_the_same_tokens_as_the_engine_alone():
    prompts = [[(i * 7 + j) % 50 for j in range(3 + 5 * i)] for i in range(8)]
    request_params = [params(15 + i) if i % 2 else params(15 + i, temperature=0.9, top_k=10, seed=i) for i in range(8)]
    expected = []
    for prompt, p in zip(prompts, request_params):                      # one at a time, no server
        engine = make_engine()
        engine.add_request(0, prompt, p)
        expected.append([])
        while engine.has_unfinished_requests():
            expected[-1] += [output.token_id for output in engine.step()]

    async def all_users(async_engine):
        async def user(i):
            await asyncio.sleep(0.003 * i)                              # arrive in the middle of the others' steps
            return await tokens_of(async_engine, prompts[i], request_params[i])
        return await asyncio.gather(*(user(i) for i in range(8)))
    assert run_with_async_engine(make_engine(), all_users) == expected


def test_a_bad_request_only_hurts_its_own_user():
    async def test(async_engine):
        good = asyncio.ensure_future(tokens_of(async_engine, [1, 2, 3], params(30)))
        with pytest.raises(ValueError, match="fills max_len_cache"):
            await async_engine.generate([1] * 500, params())
        assert len(await good) == 30
    run_with_async_engine(make_engine(), test)


def test_queue_full_then_works_again():
    async def test(async_engine):
        streams = [await async_engine.generate([1, 2], params(LONG)) for _ in range(1)]
        while not async_engine.engine_host.engine.scheduler.running:
            await asyncio.sleep(0.001)
        streams.append(await async_engine.generate([1, 2], params(LONG)))   # waits: only one runs at a time
        with pytest.raises(QueueFullError):
            await async_engine.generate([1, 2], params())
        for stream in streams:
            stream.close()
        assert len(await tokens_of(async_engine, [1, 2], params(5))) == 5
    run_with_async_engine(make_engine(SLOW_STEP_SECONDS, max_num_seqs=1, max_waiting=1), test)


def test_user_leaves_while_waiting_to_be_accepted():
    engine = make_engine(step_seconds=0.2)

    async def test(async_engine):
        first = await async_engine.generate([1, 2], params(3))
        await asyncio.sleep(0.05)                                       # the engine is now inside a step
        second = asyncio.ensure_future(async_engine.generate([3, 4], params(LONG)))
        await asyncio.sleep(0.02)
        second.cancel()
        assert len([output async for output in first]) == 3
        assert await asyncio.to_thread(everything_is_free, engine)
    run_with_async_engine(engine, test)


def test_crash_reaches_every_user_and_later_ones():
    engine = make_engine(SLOW_STEP_SECONDS)
    real_step, num_steps = engine.step, []

    def step_that_crashes():
        num_steps.append(1)
        if len(num_steps) == 5:
            raise RuntimeError("secret internal detail")
        return real_step()
    engine.step = step_that_crashes

    async def test(async_engine):
        results = await asyncio.gather(*(tokens_of(async_engine, [1, 2], params(LONG)) for _ in range(3)),
                                       return_exceptions=True)
        assert all(isinstance(r, EngineStoppedError) and "secret" not in str(r) for r in results)
        assert not async_engine.is_running
        with pytest.raises(EngineStoppedError):
            await async_engine.generate([1], params())
    run_with_async_engine(engine, test)


def test_shutdown_leaves_nobody_waiting():
    async def test(async_engine):
        user = asyncio.ensure_future(tokens_of(async_engine, [1, 2], params(LONG)))
        await asyncio.sleep(0.05)
        await asyncio.to_thread(async_engine.shutdown)
        with pytest.raises(EngineStoppedError, match="shutting down"):
            await user
    run_with_async_engine(make_engine(SLOW_STEP_SECONDS), test)


# ---------------------------------------------------------------- detokenizer

def test_split_characters_are_never_shown_half():
    text = "Hi 😀, नमस्ते! é"
    detokenizer = IncrementalDetokenizer(ByteTokenizer())
    pieces = [detokenizer.add_token(byte) for byte in text.encode("utf-8")]
    assert "".join(pieces) == text and detokenizer.flush() == ""
    assert not any("\ufffd" in piece for piece in pieces)
    assert "😀" in pieces


def test_flush_gives_the_rest():
    detokenizer = IncrementalDetokenizer(ByteTokenizer())
    pieces = [detokenizer.add_token(byte) for byte in "a😀".encode("utf-8")[:3]]    # cut in the middle of the emoji
    assert "".join(pieces) == "a" and detokenizer.flush() == "\ufffd"


# ---------------------------------------------------------------- API keys

def test_api_keys_file(tmp_path):
    path = tmp_path / "keys.env"
    path.write_text("# comment\nacme=key-a\nzoo=key-z\n", encoding="utf-8")
    keys = load_api_keys(path)
    acme, zoo = keys.tenant_of_api_key("key-a"), keys.tenant_of_api_key("key-z")
    assert (acme.name, zoo.name) == ("acme", "zoo") and acme.cache_salt != zoo.cache_salt
    assert keys.tenant_of_api_key("key-") is None and keys.tenant_of_api_key("") is None
    assert load_api_keys(path).tenant_of_api_key("key-a").cache_salt != acme.cache_salt      # new at every start
    for bad in ({}, {"a": ""}, {"a": "same", "b": "same"}):
        with pytest.raises(ValueError):
            ApiKeys(bad)


def test_no_keys_only_on_this_computer():
    for host in ("127.0.0.1", "localhost", "::1"):
        check_host_is_safe(host, None)
    for host in ("0.0.0.0", "192.168.1.5", "example.com", "::"):
        with pytest.raises(ValueError):
            check_host_is_safe(host, None)
        check_host_is_safe(host, ApiKeys({"a": "k"}))


# ---------------------------------------------------------------- over HTTP

class running_server:
    """`with running_server(engine) as client:` a real server on a free port, and an HTTP client for it.
    engine: an LLMEngine (runs in a thread), or an EngineProcess."""
    def __init__(self, engine, **app_arguments):
        app_arguments = {"default_sampling": {"temperature": 0.0, "top_p": 1.0, "top_k": 0}, **app_arguments}
        host = EngineThread(engine) if isinstance(engine, LLMEngine) else engine
        app = create_app(AsyncEngine(host), WordTokenizer(), MODEL, **app_arguments)
        self.server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error", timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.server.run)

    def __enter__(self):
        self.thread.start()
        while not self.server.started:
            time.sleep(0.01)
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30)
        return self.client

    def __exit__(self, *_):
        self.client.close()
        self.server.should_exit = True
        self.thread.join(20)
        assert not self.thread.is_alive()


def question(text="1 2 3", **fields):
    return {"model": MODEL, "messages": [{"role": "user", "content": text}], "max_tokens": 6, "ignore_eos": True, **fields}


def ask_streaming(client, body, **kwargs):
    with client.stream("POST", "/v1/chat/completions", json={**body, "stream": True}, **kwargs) as response:
        assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
        lines = [line.removeprefix("data: ") for line in response.iter_lines() if line]
    assert lines[-1] == "[DONE]"
    return [json.loads(line) for line in lines[:-1]]


def test_answer_with_and_without_streaming():
    engine = make_engine()
    engine.add_request(0, [1, 2, 3], params(6))
    expected = ""
    while engine.has_unfinished_requests():
        expected += "".join(f"{output.token_id} " for output in engine.step())
    with running_server(make_engine()) as client:
        full = client.post("/v1/chat/completions", json=question()).json()
        assert full["object"] == "chat.completion"
        assert full["choices"][0]["message"] == {"role": "assistant", "content": expected}
        assert full["choices"][0]["finish_reason"] == "length"
        assert full["usage"] == {"prompt_tokens": 3, "completion_tokens": 6, "total_tokens": 9}

        chunks = ask_streaming(client, question(stream_options={"include_usage": True}))
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks[:-1]) == expected
        assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
        assert [c["choices"][0]["finish_reason"] for c in chunks[:-1]] == [None] * 7 + ["length"]
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == full["usage"]
        assert len({c["id"] for c in chunks}) == 1
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/v1/models").json()["data"][0]["id"] == MODEL


@pytest.mark.parametrize("fields, status, message", [
    (dict(stop=["x"]), 400, "stop: not supported"),
    (dict(n=2), 400, "n: not supported"),
    (dict(tools=[{"type": "function"}]), 400, "tools: not supported"),
    (dict(temperature=-1), 400, "temperature"),
    (dict(top_k=10**30), 400, "top_k"),
    (dict(seed=2**70), 400, "seed"),
    (dict(max_tokens=0), 400, "max_tokens"),
    (dict(max_tokens=10**6), 400, "at most"),
    (dict(messages=[]), 400, "messages"),
    (dict(messages=[{"role": "user", "content": "1 " * 300}]), 400, "fills max_len_cache"),
    (dict(model="gpt"), 404, "not served"),
])
def test_wrong_requests_get_a_clear_error(shared_client, fields, status, message):
    for stream in (False, True):
        response = shared_client.post("/v1/chat/completions", json=question(**fields, stream=stream))
        assert response.status_code == status and message in response.json()["error"]["message"]
    assert shared_client.post("/v1/chat/completions", json=question()).status_code == 200      # still fine


@pytest.fixture(scope="module")
def shared_client():
    with running_server(make_engine()) as client:
        yield client


def test_switched_off_fields_are_accepted(shared_client):
    body = question(n=1, stop=None, frequency_penalty=0, presence_penalty=0.0, tools=[], logprobs=False, user="me")
    assert shared_client.post("/v1/chat/completions", json=body).status_code == 200
    parts = question(messages=[{"role": "user", "content": [{"type": "text", "text": "1 2 3"}]}])
    assert shared_client.post("/v1/chat/completions", json=parts).json()["usage"]["prompt_tokens"] == 3
    thinking = question(chat_template_kwargs={"enable_thinking": True})
    assert shared_client.post("/v1/chat/completions", json=thinking).json()["usage"]["prompt_tokens"] == 4
    assert shared_client.post("/v1/chat/completions", content="{oops", headers={"content-type": "application/json"}).status_code == 400


@pytest.mark.parametrize("stream", [True, False])
def test_disconnect_frees_the_memory(stream):
    engine = make_engine(SLOW_STEP_SECONDS)
    with running_server(engine) as client:
        if stream:
            with client.stream("POST", "/v1/chat/completions", json=question(max_tokens=LONG, stream=True)) as response:
                lines = response.iter_lines()
                for _ in range(8):
                    next(lines)
                request = next(iter(engine.scheduler.requests.values()))
        else:
            with pytest.raises(httpx.ReadTimeout):
                client.post("/v1/chat/completions", json=question(max_tokens=LONG), timeout=0.3)
            request = next(iter(engine.scheduler.requests.values()), None)
        assert everything_is_free(engine, seconds=1)                    # finishing normally would take 2 seconds
        assert request is None or request.finish_reason == "abort"
        assert client.post("/v1/chat/completions", json=question()).status_code == 200


def test_too_many_users_get_429():
    with running_server(make_engine(SLOW_STEP_SECONDS, max_num_seqs=1, max_waiting=1)) as client:
        def ask(results):
            results.append(client.post("/v1/chat/completions", json=question(max_tokens=30)).status_code)
        results = []
        threads = [threading.Thread(target=ask, args=(results,)) for _ in range(6)]
        [t.start() for t in threads], [t.join() for t in threads]
        assert set(results) == {200, 429}


def test_crash_over_http():
    engine = make_engine()
    real_step, num_steps = engine.step, []

    def step_that_crashes():
        num_steps.append(1)
        if len(num_steps) == 4:
            raise RuntimeError("secret internal detail")
        return real_step()
    engine.step = step_that_crashes
    with running_server(engine) as client:
        chunks = ask_streaming(client, question(max_tokens=50))
        assert chunks[-1]["error"]["message"] == "the engine crashed"
        assert client.post("/v1/chat/completions", json=question()).status_code == 500
        assert client.get("/health").status_code == 503


def test_api_keys_and_separate_caches():
    engine = make_engine()
    with running_server(engine, api_keys=ApiKeys({"acme": "key-a", "zoo": "key-z"})) as client:
        def ask(headers):
            return client.post("/v1/chat/completions", json=question(" ".join("5" for _ in range(17))), headers=headers)
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "key-a"}, {"Authorization": "Basic key-a"}):
            assert ask(headers).status_code == 401
        assert client.get("/v1/models").status_code == 401 and client.get("/health").status_code == 200
        hits = []
        for key in ("key-a", "key-z", "key-a"):
            before = engine.cache.num_prompt_tokens_hit
            assert ask({"Authorization": f"Bearer {key}"}).status_code == 200
            hits.append(engine.cache.num_prompt_tokens_hit - before)
        assert hits == [0, 0, 16]                                       # zoo never sees acme's blocks; acme does


def test_default_sampling_comes_from_the_model(tmp_path):
    (tmp_path / "generation_config.json").write_text('{"do_sample": true, "temperature": 0.6, "top_k": 20, "top_p": 0.95}')
    assert load_default_sampling(tmp_path) == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    assert load_default_sampling(tmp_path / "none") == {"temperature": 1.0, "top_p": 1.0, "top_k": 0}
