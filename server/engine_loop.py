"""The engine's side of the bridge: the loop that owns LLMEngine, and the messages it exchanges with the server.
See architecture_docs/server.md, "Two processes".

EngineLoop does not know where it runs. Two hosts start it, with the same four functions (start, send, join, is_alive):
    EngineProcess (engine_process.py)   in a process of its own: the server's Python never slows the engine down
    EngineThread  (here)                in a thread of the server process: for tests, and to compare"""
import logging
import queue
import threading
from dataclasses import dataclass
from typing import Hashable, Optional
from engine.sampling_params import SamplingParams
from engine.scheduler import QueueFullError

logger = logging.getLogger(__name__)
CRASHED = "the engine crashed"                   # all a user learns; the details are in the server's log
SHUTTING_DOWN = "the server is shutting down"


# ---------------------------------------------------------------- commands: server -> engine

@dataclass
class AddCommand:
    request_id: str
    prompt_token_ids: list
    params: SamplingParams
    cache_salt: Optional[Hashable]


@dataclass
class AbortCommand:
    request_id: str


@dataclass
class ShutdownCommand:
    """Stop after the current step."""


# ---------------------------------------------------------------- messages: engine -> server

@dataclass
class EngineReady:
    """The first message: the model is loaded."""
    description: str


@dataclass
class RequestAccepted:
    """The engine took the request: it is in the waiting queue."""
    request_id: str


@dataclass
class RequestRejected:
    request_id: str
    error: Exception                             # ValueError: bad request; QueueFullError: too busy


@dataclass
class StepOutputs:
    """All new tokens of one step, in one message: a list of RequestOutput."""
    outputs: list


@dataclass
class EngineStopped:
    """The last message: no request can run any more."""
    reason: str


class EngineLoop:
    """The only code that touches the LLMEngine, so the scheduler and the KV cache need no locks."""

    def __init__(self, engine, receive_command, send_message):
        """receive_command(wait): the next command; raises queue.Empty when there is none and wait is False.
        send_message(message): hands a message over without waiting for the server."""
        self.engine = engine
        self.receive_command, self.send_message = receive_command, send_message

    def run(self):
        """Until a ShutdownCommand or a crash. The last message is always EngineStopped."""
        reason = SHUTTING_DOWN
        try:
            while self._apply_commands(wait_for_one=not self.engine.has_unfinished_requests()):
                if self.engine.has_unfinished_requests():
                    outputs = self.engine.step()
                    if outputs:
                        self.send_message(StepOutputs(outputs))
        except Exception:
            logger.exception(CRASHED)
            reason = CRASHED
        self.send_message(EngineStopped(reason))

    def _apply_commands(self, wait_for_one):
        """Do everything the server asked since the last step. wait_for_one: the engine has no work, so sleep until
        a command arrives instead of spinning. Returns False when the loop must end."""
        while True:
            try:
                command = self.receive_command(wait_for_one)
            except queue.Empty:
                return True
            wait_for_one = False                 # got one: take the rest without waiting
            if isinstance(command, AddCommand):
                self._add_request(command)
            elif isinstance(command, AbortCommand):
                self.engine.abort_request(command.request_id)
            else:                                # ShutdownCommand
                return False

    def _add_request(self, command):
        try:
            self.engine.add_request(command.request_id, command.prompt_token_ids, command.params, command.cache_salt)
        except QueueFullError as error:          # this user's problem only: the others keep running
            self.send_message(RequestRejected(command.request_id, QueueFullError(str(error))))
        except ValueError as error:
            self.send_message(RequestRejected(command.request_id, ValueError(str(error))))
        else:
            self.send_message(RequestAccepted(command.request_id))


class EngineThread:
    """Runs an EngineLoop in a thread of this process."""

    def __init__(self, engine, description=""):
        self.engine, self.description = engine, description
        self.commands = queue.Queue()
        self.thread = None

    def start(self, on_message):
        """on_message(message) is called for every message, from the engine's thread."""
        loop = EngineLoop(self.engine, lambda wait: self.commands.get(block=wait), on_message)
        self.thread = threading.Thread(target=loop.run, name="engine", daemon=True)
        self.thread.start()

    def send(self, command):
        self.commands.put(command)

    def join(self, timeout):
        self.thread.join(timeout)

    def is_alive(self):
        return self.thread is not None and self.thread.is_alive()
