"""The bridge between users (async, many at once) and LLMEngine (one blocking step() after another).

Two threads that only exchange messages (architecture_docs/server.md):
    server thread   runs the web app; calls generate() for every user
    engine thread   runs _run_engine_loop(); the ONLY thread that touches LLMEngine, so the scheduler and the
                    KV cache need no locks
Messages:
    command_queue           one, shared: AddCommand and AbortCommand, server -> engine
    RequestStream.queue     one per user: RequestAccepted, then RequestOutputs, or an error, engine -> server
This file knows nothing about HTTP or text: token IDs in, token IDs out."""
import asyncio
import logging
import queue
import threading
import uuid
from dataclasses import dataclass
from typing import Hashable, Optional
from engine.sampling_params import SamplingParams

logger = logging.getLogger(__name__)
SHUTDOWN_TIMEOUT_SECONDS = 60          # longest wait for the engine thread's current step when stopping


class EngineStoppedError(Exception):
    """The engine crashed or was shut down: no request can run any more."""


@dataclass
class AddCommand:
    stream: "RequestStream"
    prompt_token_ids: list
    params: SamplingParams
    cache_salt: Optional[Hashable]


@dataclass
class AbortCommand:
    request_id: str


class RequestAccepted:
    """The engine took the request: it is in the waiting queue."""


class RequestStream:
    """One user's end of the bridge: `async for output in stream` gives a RequestOutput per new token.
    Always call close() when done with it, also after an error: if the request is still running (the user
    left), that aborts it and frees its KV-cache blocks. Used from the server thread, except send()."""

    def __init__(self, async_engine):
        self.request_id = f"chatcmpl-{uuid.uuid4().hex}"
        self.async_engine = async_engine
        self.event_loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        self.is_finished = False

    def send(self, message):
        """Engine thread: hand a message to this user. asyncio.Queue is not thread-safe, so the server
        thread's event loop is asked to do the put."""
        try:
            self.event_loop.call_soon_threadsafe(self.queue.put_nowait, message)
        except RuntimeError:
            pass                                   # the event loop is closed: the server is gone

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
    def __init__(self, engine):
        """engine: an LLMEngine. After start(), nobody else may touch it."""
        self.engine = engine
        self.command_queue = queue.Queue()
        self.stream_of_request = {}                # request_id -> RequestStream; engine thread only
        self.thread = threading.Thread(target=self._run_engine_loop, name="engine", daemon=True)
        self.is_shutting_down = threading.Event()
        self.stop_reason = None                    # why the engine no longer runs; None = it runs
        self.stop_lock = threading.Lock()          # makes "check stop_reason, then queue a command" one action

    # ---------------------------------------------------------------- server thread

    def start(self):
        self.thread.start()

    @property
    def is_running(self):
        return self.thread.is_alive() and self.stop_reason is None

    async def generate(self, prompt_token_ids, params, cache_salt=None):
        """Hand a request to the engine and wait until it is accepted. Returns its RequestStream.
        Raises what LLMEngine.add_request raises (ValueError: bad request; QueueFullError: too busy),
        or EngineStoppedError. Raising here, before the first token, lets the web app still answer 400 or 429."""
        stream = RequestStream(self)
        self._send_command(AddCommand(stream, prompt_token_ids, params, cache_salt))
        try:
            await stream.receive()                 # RequestAccepted, or raises
        except asyncio.CancelledError:
            stream.close()                         # the user left while we waited
            raise
        return stream

    def abort(self, request_id):
        """The user left. Does nothing if the request already finished."""
        try:
            self._send_command(AbortCommand(request_id))
        except EngineStoppedError:
            pass                                   # nothing runs any more

    def shutdown(self):
        """Stop after the current step. Every unfinished request gets an EngineStoppedError."""
        self.is_shutting_down.set()
        self.command_queue.put(None)               # wakes the engine thread if it is waiting for a command
        if self.thread.is_alive():
            self.thread.join(SHUTDOWN_TIMEOUT_SECONDS)

    def _send_command(self, command):
        with self.stop_lock:
            if self.stop_reason is not None:
                raise EngineStoppedError(self.stop_reason)
            self.command_queue.put(command)

    # ---------------------------------------------------------------- engine thread

    def _run_engine_loop(self):
        reason = "the server is shutting down"
        try:
            while not self.is_shutting_down.is_set():
                self._apply_commands(wait_for_one=not self.engine.has_unfinished_requests())
                if self.engine.has_unfinished_requests() and not self.is_shutting_down.is_set():
                    self._deliver(self.engine.step())
        except Exception:
            logger.exception("the engine crashed")  # full details in the server's log only
            reason = "the engine crashed"
        finally:
            self._stop(reason)

    def _apply_commands(self, wait_for_one):
        """Do everything the server asked since the last step. wait_for_one: the engine has no work, so sleep
        until a command arrives instead of spinning."""
        while True:
            try:
                command = self.command_queue.get(block=wait_for_one)
            except queue.Empty:
                return
            wait_for_one = False                   # got one: take the rest without waiting
            if isinstance(command, AddCommand):
                self._add_request(command)
            elif isinstance(command, AbortCommand):
                self.engine.abort_request(command.request_id)
                self.stream_of_request.pop(command.request_id, None)

    def _add_request(self, command):
        stream = command.stream
        try:
            self.engine.add_request(stream.request_id, command.prompt_token_ids, command.params, command.cache_salt)
        except Exception as error:                 # this user's problem only: the others keep running
            stream.send(error)
        else:
            self.stream_of_request[stream.request_id] = stream
            stream.send(RequestAccepted())

    def _deliver(self, outputs):
        """Give every new token to the user who asked for it."""
        for output in outputs:
            self.stream_of_request[output.request_id].send(output)
            if output.finished:
                del self.stream_of_request[output.request_id]

    def _stop(self, reason):
        """No more steps. Nobody may be left waiting for an answer that never comes: neither the running
        requests, nor commands still in the queue, nor (stop_reason) requests that arrive later."""
        with self.stop_lock:
            self.stop_reason = reason
        waiting_streams = list(self.stream_of_request.values())
        while not self.command_queue.empty():
            command = self.command_queue.get()
            if isinstance(command, AddCommand):
                waiting_streams.append(command.stream)
        self.stream_of_request.clear()
        for stream in waiting_streams:
            stream.send(EngineStoppedError(reason))
