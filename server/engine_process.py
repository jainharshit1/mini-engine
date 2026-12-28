"""The engine in a process of its own. See architecture_docs/server.md, "Two processes".

Why: one Python process runs one thread's Python code at a time. In one process, the server's work for every token
(text, JSON, sending) and the engine's work for every step hold each other up. Two processes have a Python each.

    server process                                   engine process
    EngineProcess.send()          -- commands -->    main thread: EngineLoop (LLMEngine, the GPU)
    thread _receive_messages()    <-- messages --    thread _send_messages(): the engine never waits for the server"""
import logging
import multiprocessing
import queue
import signal
import threading
import time
from engine.config import describe_device, load_settings, set_torch_threads
from engine.sampling_params import SamplingParams
from server.engine_loop import CRASHED, EngineLoop, EngineReady, EngineStopped, ShutdownCommand

logger = logging.getLogger(__name__)
WARM_UP_NEW_TOKENS = 2             # one prefill step + one decode step: every GPU kernel is compiled before users come
SEND_REST_SECONDS = 5              # when stopping: how long the last messages may take
TERMINATE_SECONDS = 10             # after asking the process to end by force


def load_engine():
    """Load the model as config.env says and warm it up. Returns (LLMEngine, one line that describes it)."""
    from engine.llm_engine import LLMEngine
    from engine.qwen3 import load_config, load_eos_ids, load_weights
    start = time.perf_counter()
    settings = load_settings()
    set_torch_threads(settings)
    engine = LLMEngine(load_weights(), load_config(), eos_token_ids=load_eos_ids())
    engine.add_request("warm-up", [1, 2], SamplingParams(temperature=0, max_tokens=WARM_UP_NEW_TOKENS, ignore_eos=True))
    while engine.has_unfinished_requests():
        engine.step()
    on_or_off = lambda is_on: "on" if is_on else "off"
    return engine, (f"{settings.model_dir.name} ready in {time.perf_counter() - start:.1f} s on "
                    f"{describe_device(settings.torch_device)}, {settings.torch_dtype}, attention: {engine.attention_backend.name}, "
                    f"merged jobs: {on_or_off(engine.merged_layer is not None)}, "
                    f"decode graph: {on_or_off(engine.decode_graphs is not None)}, "
                    f"prefill graph: {on_or_off(engine.prefill_graphs is not None)}, prepare ahead: {on_or_off(engine.prepare_ahead)}")


def run_engine_process(load, commands, messages):
    """The engine process, from start to end. load() -> (engine, description). commands, messages: pipe ends."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl+C reaches both processes: the server decides, and tells us
    outbox = queue.SimpleQueue()                     # messages the server has not read yet
    sender = threading.Thread(target=_send_messages, args=(outbox, messages), name="sender", daemon=True)
    sender.start()
    try:
        engine, description = load()
    except Exception:
        logger.exception("the engine could not start")
        outbox.put(EngineStopped("the engine could not start"))
    else:
        outbox.put(EngineReady(description))
        EngineLoop(engine, lambda wait: _receive_command(commands, wait), outbox.put).run()
    outbox.put(None)
    sender.join(SEND_REST_SECONDS)


def _receive_command(commands, wait):
    if not wait and not commands.poll():
        raise queue.Empty
    try:
        return commands.recv()
    except (EOFError, OSError):                      # the server process is gone, however it died:
        return ShutdownCommand()                     # end too, or the GPU's memory would stay taken


def _send_messages(outbox, messages):
    while (message := outbox.get()) is not None:
        try:
            messages.send(message)
        except OSError:                              # the server process is gone
            return


class EngineProcess:
    """The server's handle on the engine process."""

    def __init__(self, load=load_engine):
        """load runs in the new process, so it must be a function that can be imported there."""
        self.load, self.description = load, ""
        self.process = self.commands = None
        self.send_lock = threading.Lock()

    def start(self, on_message):
        """Start the process and wait until the model is loaded. After that, on_message(message) is called for every
        message, from a thread of its own. Raises RuntimeError if the engine could not start."""
        context = multiprocessing.get_context("spawn")        # a fresh Python: CUDA does not survive a fork
        commands_out, self.commands = context.Pipe(duplex=False)
        messages, messages_in = context.Pipe(duplex=False)
        self.process = context.Process(target=run_engine_process, args=(self.load, commands_out, messages_in),
                                       name="engine", daemon=True)
        self.process.start()
        commands_out.close(), messages_in.close()             # the engine's ends: only it may hold them open, so that
                                                              # each side notices when the other one is gone
        try:
            first = messages.recv()
        except EOFError:
            first = EngineStopped(CRASHED)
        if not isinstance(first, EngineReady):
            self.join(TERMINATE_SECONDS)
            raise RuntimeError(f"{first.reason} (details above)")
        self.description = first.description
        threading.Thread(target=self._receive_messages, args=(messages, on_message), name="receiver", daemon=True).start()

    def _receive_messages(self, messages, on_message):
        message = None
        while not isinstance(message, EngineStopped):
            try:
                message = messages.recv()
            except (EOFError, OSError):                       # killed, or crashed below Python
                logger.error("the engine process ended unexpectedly")
                message = EngineStopped(CRASHED)
            on_message(message)

    def send(self, command):
        try:
            with self.send_lock:
                self.commands.send(command)
        except OSError:
            pass                                              # it is gone; _receive_messages reports that

    def join(self, timeout):
        """Wait for the process to end; after timeout seconds, make it."""
        self.process.join(timeout)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(TERMINATE_SECONDS)

    def is_alive(self):
        return self.process is not None and self.process.is_alive()
