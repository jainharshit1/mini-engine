"""The web app: HTTP requests in, text out. All the engine work happens behind AsyncEngine.
    POST /v1/chat/completions    ask a question (stream or not)
    GET  /v1/models              which model is served
    GET  /health                 200 while the engine runs, 503 after it stopped"""
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException
from engine.sampling_params import SamplingParams
from engine.scheduler import QueueFullError
from server.async_engine import EngineStoppedError
from server.auth import LOCAL_TENANT
from server.detokenizer import IncrementalDetokenizer
from server.schemas import ChatCompletionRequest, ChunkMaker, error_body, full_answer

END_OF_STREAM = "data: [DONE]\n\n"                 # OpenAI's mark for "no more messages"


def load_default_sampling(model_dir):
    """The sampling settings the model's authors recommend (generation_config.json), for the fields a user
    does not send. Returns {"temperature", "top_p", "top_k"}."""
    path = Path(model_dir) / "generation_config.json"
    recommended = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if recommended.get("do_sample") is False:
        return {"temperature": 0.0, "top_p": 1.0, "top_k": 0}
    return {"temperature": recommended.get("temperature", 1.0), "top_p": recommended.get("top_p", 1.0),
            "top_k": recommended.get("top_k", 0)}


def to_sampling_params(request, default_sampling):
    """OpenAI's fields -> our SamplingParams. What the user sent wins over the default."""
    pick = lambda name: default_sampling[name] if getattr(request, name) is None else getattr(request, name)
    max_tokens = request.max_tokens if request.max_completion_tokens is None else request.max_completion_tokens
    return SamplingParams(temperature=pick("temperature"), top_p=pick("top_p"), top_k=pick("top_k"),
                          max_tokens=max_tokens, seed=request.seed, ignore_eos=request.ignore_eos)


def tokenize_chat(request, tokenizer):
    """The conversation as the model was trained to see it -> token IDs."""
    messages = [{"role": message.role, "content": message.as_text()} for message in request.messages]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=request.chat_template_kwargs.enable_thinking)
    return tokenizer.encode(text)


def create_app(async_engine, tokenizer, model_name, api_keys=None, default_sampling=None):
    """Everything is passed in, so the tests can use a tiny model. api_keys None = no key needed."""
    default_sampling = default_sampling or {"temperature": 1.0, "top_p": 1.0, "top_k": 0}

    @asynccontextmanager
    async def lifespan(app):
        async_engine.start()
        yield                                      # the server runs here
        await asyncio.to_thread(async_engine.shutdown)

    app = FastAPI(title="mini-engine", lifespan=lifespan)
    add_error_handlers(app)

    def find_tenant(http_request):
        if api_keys is None:
            return LOCAL_TENANT
        scheme, _, api_key = http_request.headers.get("authorization", "").partition(" ")
        tenant = api_keys.tenant_of_api_key(api_key.strip()) if scheme.lower() == "bearer" else None
        if tenant is None:
            raise HTTPException(401, "missing or wrong API key (header: Authorization: Bearer <key>)")
        return tenant

    @app.get("/health")
    async def health():
        if async_engine.is_running:
            return {"status": "ok"}
        return JSONResponse({"status": async_engine.stop_reason or "not started"}, status_code=503)

    @app.get("/v1/models")
    async def models(http_request: Request):
        find_tenant(http_request)
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "mini-engine"}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest, http_request: Request):
        tenant = find_tenant(http_request)
        if request.model != model_name:
            raise HTTPException(404, f"model {request.model!r} is not served here, only {model_name!r}")
        prompt_token_ids = tokenize_chat(request, tokenizer)
        params = to_sampling_params(request, default_sampling)
        stream = await async_engine.generate(prompt_token_ids, params, tenant.cache_salt)   # raises -> 400 / 429 / 500
        detokenizer = IncrementalDetokenizer(tokenizer)
        if request.stream:
            include_usage = request.stream_options is not None and request.stream_options.include_usage
            messages = stream_answer(stream, detokenizer, model_name, len(prompt_token_ids), include_usage)
            return ClosingStreamingResponse(messages, stream)
        try:
            answer = await unless_user_leaves(
                http_request, collect_answer(stream, detokenizer, model_name, len(prompt_token_ids)))
        finally:
            stream.close()
        return JSONResponse(answer)

    return app


async def text_pieces(stream, detokenizer):
    """RequestOutputs -> (new text, output). The last output also brings the text that was held back."""
    async for output in stream:
        text = detokenizer.add_token(output.token_id)
        yield (text + detokenizer.flush() if output.finished else text), output


async def collect_answer(stream, detokenizer, model_name, num_prompt_tokens):
    pieces = [piece async for piece in text_pieces(stream, detokenizer)]
    text, finish_reason = "".join(text for text, _ in pieces), pieces[-1][1].finish_reason
    return full_answer(stream.request_id, model_name, text, finish_reason, num_prompt_tokens, len(pieces))


async def stream_answer(stream, detokenizer, model_name, num_prompt_tokens, include_usage):
    """The answer as server-sent events: one "data: {json}" message per piece of text."""
    maker = ChunkMaker(stream.request_id, model_name)
    num_output_tokens = 0
    try:
        async for text, output in text_pieces(stream, detokenizer):
            if num_output_tokens == 0:              # with the first token, not before: clients time the first message
                yield as_event(maker.chunk({"role": "assistant", "content": ""}))
            num_output_tokens += 1
            if text:
                yield as_event(maker.chunk({"content": text}))
            if output.finished:
                yield as_event(maker.chunk({}, output.finish_reason))
        if include_usage:
            yield as_event(maker.usage_chunk(num_prompt_tokens, num_output_tokens))
    except EngineStoppedError as error:            # too late for a status code: 200 was already sent
        yield as_event(error_body(str(error), "server_error"))
    yield END_OF_STREAM


def as_event(message):
    return f"data: {json.dumps(message, ensure_ascii=False)}\n\n"


class ClosingStreamingResponse(StreamingResponse):
    """A StreamingResponse that always closes the RequestStream: after the last message, and also when the
    user disconnects at any moment (Starlette then cancels the response)."""

    def __init__(self, messages, stream):
        super().__init__(messages, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        self.stream = stream

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.stream.close()


async def unless_user_leaves(http_request, work):
    """Run `work` (a coroutine), but stop it when the user disconnects. Without streaming nothing is sent until
    the end, so nobody would notice, and the engine would finish an answer that no one reads."""
    async def user_leaves():
        while (await http_request.receive())["type"] != "http.disconnect":
            pass
    work_task, leave_task = asyncio.ensure_future(work), asyncio.ensure_future(user_leaves())
    try:
        await asyncio.wait({work_task, leave_task}, return_when=asyncio.FIRST_COMPLETED)
        if work_task.done():
            return work_task.result()
        raise HTTPException(499, "the user disconnected")   # nobody receives it; 499 is nginx's code for this
    finally:
        work_task.cancel()
        leave_task.cancel()


def add_error_handlers(app):
    """Every error leaves in OpenAI's format, with the status code its clients understand."""
    def answer(status_code, message, error_type):
        return JSONResponse(error_body(message, error_type), status_code=status_code)

    @app.exception_handler(RequestValidationError)
    async def wrong_fields(_, error):
        problems = []
        for problem in error.errors():
            field = ".".join(str(part) for part in problem["loc"] if part != "body")
            what = "not supported" if problem["type"] == "extra_forbidden" else problem["msg"]
            problems.append(f"{field}: {what}" if field else what)
        return answer(400, "; ".join(problems), "invalid_request_error")

    @app.exception_handler(ValueError)             # LLMEngine.add_request: prompt too long, ...
    async def bad_request(_, error):
        return answer(400, str(error), "invalid_request_error")

    @app.exception_handler(QueueFullError)
    async def too_busy(_, error):
        return answer(429, f"the server is busy, try again later: {error}", "rate_limit_error")

    @app.exception_handler(EngineStoppedError)
    async def engine_stopped(_, error):
        return answer(500, str(error), "server_error")

    @app.exception_handler(HTTPException)
    async def http_error(_, error):
        return answer(error.status_code, error.detail,
                      "server_error" if error.status_code >= 500 else "invalid_request_error")
