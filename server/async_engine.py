"""The server's side of the bridge between users (async, many at once) and LLMEngine (one blocking step() after another).
See architecture_docs/server.md, "Two processes".

    generate() ... commands -->  EngineLoop, in another process or thread (engine_process.py, engine_loop.py)
    one RequestStream per user   <-- messages: accepted, tokens, stopped

Everything here runs in the web app's event loop, except _on_message, which only passes messages on to it. So no
locks are needed. This file knows nothing about HTTP or text: token IDs in, token IDs out."""
import asyncio
import uuid
from server.engine_loop import (AbortCommand, AddCommand, EngineStopped, RequestAccepted, RequestRejected, ShutdownCommand,
                                StepOutputs)

SHUTDOWN_TIMEOUT_SECONDS = 60          # longest wait for the engine's current step when stopping


class EngineStoppedError(Exception):
    """The engine crashed or was shut down: no request can run any more."""


class RequestStream:
    """One user's end of the bridge: `async for output in stream` gives a RequestOutput per new token.
    Always call close() when done with it, also after an error: if the request is still running (the user
    left), that aborts it and frees its KV-cache blocks."""

    def __init__(self, async_engine):
        self.request_id = f"chatcmpl-{uuid.uuid4().hex}"
        self.async_engine = async_engine
        self.queue = asyncio.Queue()               # RequestAccepted, then RequestOutputs, or an error
        self.is_finished = False

    async def receive(self):
        message = await self.queue.get()
        if isinstance(message, Exception):
            self.is_finished = True                # the engine does not have this request (any more)
            raise message
        return message

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.is_finished:
            raise StopAsyncIteration
        output = await self.receive()
        self.is_finished = output.finished
        return output

    def close(self):
        if not self.is_finished:
            self.is_finished = True
            self.async_engine.abort(self.request_id)


class AsyncEngine:
    def __init__(self, engine_host):
        """engine_host: an EngineProcess or an EngineThread."""
        self.engine_host = engine_host
        self.stream_of_request = {}                # request_id -> RequestStream; event loop only
        self.event_loop = None                     # known from the first generate() on
        self.is_started = False
        self.stop_reason = None                    # why the engine no longer runs; None = it runs

    def start(self):
        """Returns when the engine can take requests. A second call does nothing."""
        if not self.is_started:
            self.is_started = True
            self.engine_host.start(self._on_message)

    @property
    def is_running(self):
        return self.engine_host.is_alive() and self.stop_reason is None

    async def generate(self, prompt_token_ids, params, cache_salt=None):
        """Hand a request to the engine and wait until it is accepted. Returns its RequestStream.
        Raises what LLMEngine.add_request raises (ValueError: bad request; QueueFullError: too busy),
        or EngineStoppedError. Raising here, before the first token, lets the web app still answer 400 or 429."""
        self.event_loop = asyncio.get_running_loop()
        stream = RequestStream(self)
        self.stream_of_request[stream.request_id] = stream     # first this, then the check: _stop fails every
        if self.stop_reason is not None:                       # stream it finds, and later ones see the reason
            del self.stream_of_request[stream.request_id]
            raise EngineStoppedError(self.stop_reason)
        self.engine_host.send(AddCommand(stream.request_id, prompt_token_ids, params, cache_salt))
        try:
            await stream.receive()                 # RequestAccepted, or raises
        except asyncio.CancelledError:
            stream.close()                         # the user left while we waited
            raise
        return stream

    def abort(self, request_id):
        """The user left: free the request's memory. Tokens already on their way are dropped."""
        self.stream_of_request.pop(request_id, None)
        if self.stop_reason is None:
            self.engine_host.send(AbortCommand(request_id))

    def shutdown(self):
        """Stop after the current step. Every unfinished request gets an EngineStoppedError."""
        if self.is_started:
            self.engine_host.send(ShutdownCommand())
            self.engine_host.join(SHUTDOWN_TIMEOUT_SECONDS)

    # ---------------------------------------------------------------- messages from the engine

    def _on_message(self, message):
        """Called from another thread: hand the message to the event loop. One handover per step, not per token."""
        if isinstance(message, EngineStopped):
            self.stop_reason = message.reason      # at once: later requests are refused
        if self.event_loop is not None:
            try:
                self.event_loop.call_soon_threadsafe(self._deliver, message)
            except RuntimeError:
                pass                               # the event loop is closed: nobody is waiting any more

    def _deliver(self, message):
        """Event loop: give everybody their part of the message."""
        if isinstance(message, StepOutputs):
            for output in message.outputs:
                stream = self.stream_of_request.get(output.request_id)
                if stream is None:
                    continue                       # the user left while this token was on its way
                stream.queue.put_nowait(output)
                if output.finished:
                    del self.stream_of_request[output.request_id]
        elif isinstance(message, RequestAccepted):
            if message.request_id in self.stream_of_request:
                self.stream_of_request[message.request_id].queue.put_nowait(message)
        elif isinstance(message, RequestRejected):
            stream = self.stream_of_request.pop(message.request_id, None)
            if stream is not None:
                stream.queue.put_nowait(message.error)
        elif isinstance(message, EngineStopped):   # nobody may be left waiting for an answer that never comes
            for stream in self.stream_of_request.values():
                stream.queue.put_nowait(EngineStoppedError(message.reason))
            self.stream_of_request.clear()
