"""Draw how busy the GPU was while requests were running, with the decode step launched job by job and replayed
from its recording. Needs an NVIDIA GPU and matplotlib (pip install matplotlib). Run from the repo root:
    python scripts/plot_gpu_usage.py                    # 1 request
    python scripts/plot_gpu_usage.py --requests 64
Options:  --dataset <ShareGPT json>    --output <png file>

The picture has two parts, because they answer different questions:
    top      nvidia-smi's "GPU utilisation" over time: the share of time in which ANY job was running, averaged by
             the driver. Simple, but too coarse to see the short waits between jobs.
    bottom   one decode step from PyTorch's profiler, which knows when every single GPU job started and ended: how
             much of each 0.1 ms the GPU was working. The empty part above the colour is waiting.
             The profiler slows Python down a little, so trust the pattern more than the exact milliseconds.
"""
import argparse, json, statistics, subprocess, sys, tempfile, threading, time
from pathlib import Path
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import bench_engine as bench
from engine.decode_graph import DecodeGraphRunner
from engine.sampling_params import SamplingParams

DEFAULT_OUTPUT = "gpu_usage_{requests}_requests.png"
SAMPLE_EVERY_MS = 50                                # how often nvidia-smi is asked
IDLE_SECONDS, RUN_SECONDS = 1.0, 6.0                # each run is drawn with a little idle time around it
NUM_PROFILED_STEPS = 6
BIN_MS = 0.1                                        # the bottom part: one column per 0.1 ms
GPU_EVENT_KINDS = ("kernel", "gpu_memcpy", "gpu_memset")
JOB_BY_JOB, REPLAYED = "Launched job by job", "Recorded and replayed"
COLOR_OF_MODE = {JOB_BY_JOB: "#f47230", REPLAYED: "#257de0"}
INK, MUTED_INK, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"


def add_requests(engine, prompts):
    params = SamplingParams(temperature=0, max_tokens=bench.NUM_NEW_TOKENS, ignore_eos=True)
    for i, prompt in enumerate(prompts):
        engine.add_request(f"request-{i}", prompt, params)


def abort_all(engine):
    for request_id in list(engine.scheduler.requests):
        engine.abort_request(request_id)


def sample_utilisation(engine, prompts):
    """Keep the requests running for RUN_SECONDS (finished ones start again) while nvidia-smi is sampled.
    Returns [(seconds since the requests started, percent)]."""
    samples = []
    process = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu",
                                "--format=csv,noheader,nounits", "-lms", str(SAMPLE_EVERY_MS)],
                               stdout=subprocess.PIPE, text=True)

    def read_samples():
        for line in process.stdout:
            samples.append((time.perf_counter(), float(line)))
    reader = threading.Thread(target=read_samples, daemon=True)
    reader.start()
    time.sleep(IDLE_SECONDS)
    start = time.perf_counter()
    while time.perf_counter() - start < RUN_SECONDS:
        if not engine.has_unfinished_requests():
            add_requests(engine, prompts)
        engine.step()
    abort_all(engine)
    time.sleep(IDLE_SECONDS)
    process.terminate()
    reader.join()
    return [(when - start, percent) for when, percent in samples]


def profiler():
    return torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA])


def profile_decode_step(engine, prompts):
    """Returns (length of one decode step in ms, [(start ms, duration ms)] of every GPU job in it)."""
    add_requests(engine, prompts)
    while any(n != 1 for n in engine.last_num_tokens_to_run_of_req.values()) or engine.scheduler.waiting:
        engine.step()                               # until everybody decodes
    engine.step()
    with profiler() as profile:
        for _ in range(NUM_PROFILED_STEPS):
            engine.step()
    abort_all(engine)
    with tempfile.TemporaryDirectory() as folder:
        trace_file = Path(folder) / "trace.json"
        profile.export_chrome_trace(str(trace_file))
        events = json.loads(trace_file.read_text())["traceEvents"]
    return middle_step(events)


def middle_step(events):
    """Every step ends when the chosen tokens are copied back to the CPU (DtoH): cut the trace there."""
    jobs = sorted((e["ts"], e["dur"], e["name"]) for e in events if e.get("cat") in GPU_EVENT_KINDS)
    step_ends = [ts + dur for ts, dur, name in jobs if "DtoH" in name]
    if len(step_ends) < 2:
        raise RuntimeError(f"the profiler saw {len(jobs)} GPU jobs and {len(step_ends)} finished steps: cannot cut out one step")
    steps = list(zip(step_ends, step_ends[1:]))
    start, end = sorted(steps, key=lambda step: step[1] - step[0])[len(steps) // 2]      # the median one
    return (end - start) / 1000, [((ts - start) / 1000, dur / 1000) for ts, dur, _ in jobs if start <= ts < end]


def busy_ms(jobs):
    """Time covered by at least one job (overlaps count once)."""
    busy, covered_until = 0.0, 0.0
    for start, duration in jobs:
        busy += max(0.0, start + duration - max(start, covered_until))
        covered_until = max(covered_until, start + duration)
    return busy


def busy_percent_of_bin(jobs, length):
    """Cut the step into columns of BIN_MS -> how much of each one the GPU was working, in percent."""
    busy, covered_until = [0.0] * (int(length / BIN_MS) + 1), 0.0
    for start, duration in jobs:
        now, end = max(start, covered_until), min(start + duration, length)
        covered_until = max(covered_until, end)
        while now < end:                            # a job can reach over several columns
            column = min(int(now / BIN_MS), len(busy) - 1)
            column_end = end if column == len(busy) - 1 else max(min(end, (column + 1) * BIN_MS), now + 1e-9)
            busy[column] += column_end - now
            now = column_end
    return [min(100.0, 100 * b / BIN_MS) for b in busy]


def draw(samples_of_mode, step_of_mode, num_requests, title, output):
    import matplotlib
    matplotlib.use("Agg")                           # no window needed: works over SSH
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED_INK, "xtick.color": MUTED_INK,
                         "ytick.color": MUTED_INK, "axes.edgecolor": GRID, "axes.facecolor": SURFACE,
                         "figure.facecolor": SURFACE})
    figure, axes = plt.subplots(3, 1, figsize=(11, 8), height_ratios=[2.4, 1, 1])
    figure.suptitle(f"GPU use with {num_requests} request{'s' if num_requests > 1 else ''} running", x=0.07, y=0.975,
                    ha="left", fontsize=15, fontweight="bold")
    figure.text(0.07, 0.925, title, color=MUTED_INK, fontsize=9)

    top = axes[0]
    for mode, samples in samples_of_mode.items():
        running = [percent for when, percent in samples if 1 <= when <= RUN_SECONDS]     # 1: nvidia-smi lags a little
        average = f", average {statistics.mean(running):.0f}%" if running else ""
        top.plot([s[0] for s in samples], [s[1] for s in samples], color=COLOR_OF_MODE[mode], linewidth=2,
                 label=mode + average)
    top.axvspan(0, RUN_SECONDS, color=GRID, alpha=0.35, linewidth=0)
    top.text(0.05, 103, "requests running", color=MUTED_INK, fontsize=9)
    top.set(ylim=(0, 112), yticks=range(0, 101, 25), xlabel="seconds", ylabel="GPU utilisation (%)")
    top.set_title("Over time, as nvidia-smi reports it", loc="left", fontsize=11)
    top.grid(axis="y", color=GRID, linewidth=0.8)
    top.set_axisbelow(True)
    top.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, borderaxespad=0.2)

    longest = max(length for length, _ in step_of_mode.values())
    for axis, (mode, (length, jobs)) in zip(axes[1:], step_of_mode.items()):
        percent = busy_percent_of_bin(jobs, length)
        axis.stairs(percent, [i * BIN_MS for i in range(len(percent))] + [length], fill=True,
                    color=COLOR_OF_MODE[mode], linewidth=0)
        axis.axvline(length, color=INK, linewidth=1)
        axis.text(length + longest * 0.006, 88, "end of step", color=MUTED_INK, fontsize=9)
        axis.set(xlim=(0, longest * 1.08), ylim=(0, 105), yticks=(0, 50, 100), ylabel="busy (%)")
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.set_title(f"One decode step, {mode.lower()}: {length:.1f} ms, {len(jobs):,} GPU jobs, "
                       f"busy {100 * busy_ms(jobs) / length:.0f}% of the time", loc="left", fontsize=11)
    axes[2].set_xlabel("milliseconds")
    for axis in axes:
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(length=0)
    figure.tight_layout(rect=(0.03, 0, 1, 0.945), h_pad=1.5)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--dataset", default=bench.DEFAULT_DATASET)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    output = args.output or DEFAULT_OUTPUT.format(requests=args.requests)
    settings = bench.load_settings()
    if settings.torch_device.type != "cuda":
        parser.error("this script measures a GPU, and this engine would run on the CPU")
    prompts = bench.load_sharegpt_prompts(args.requests, args.dataset,
                                          AutoTokenizer.from_pretrained(str(settings.model_dir)))
    title, engine = bench.load_mini_engine(settings, args.requests)
    if engine.decode_graphs is None:
        parser.error("decode graphs are off (MINI_ENGINE_DECODE_GRAPH, or FlashInfer is missing): nothing to compare")
    bench.run_mini_engine(engine, prompts, 8)                          # warm-up
    graphs_of_mode = {JOB_BY_JOB: None, REPLAYED: engine.decode_graphs}

    samples_of_mode = {}
    for mode, graphs in graphs_of_mode.items():
        print(f"{mode}: running {RUN_SECONDS:.0f} s ...", flush=True)
        engine.decode_graphs = graphs
        samples_of_mode[mode] = sample_utilisation(engine, prompts)

    # after the sampling, because the profiler slows things down. The recording is made again while the profiler
    # watches, so that it can see the single jobs inside a replay.
    print("profiling one decode step of each ...", flush=True)
    with profiler():
        graphs_of_mode[REPLAYED] = DecodeGraphRunner(engine.weights, engine.cfg, engine.cache, args.requests)
        graphs_of_mode[REPLAYED].record_all_sizes()
    step_of_mode = {}
    for mode, graphs in graphs_of_mode.items():
        engine.decode_graphs = graphs
        step_of_mode[mode] = profile_decode_step(engine, prompts)
        length, jobs = step_of_mode[mode]
        print(f"{mode}: {length:.1f} ms per step, {len(jobs)} GPU jobs, busy {100 * busy_ms(jobs) / length:.0f}%")
    draw(samples_of_mode, step_of_mode, args.requests, title.split(", decode graph")[0], output)
    print(f"picture saved: {Path(output).resolve()}")


if __name__ == "__main__":
    main()
