"""Shared benchmark helpers: environment report and robust timing."""
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def environment(extra=()) -> dict:
    """Hardware and software versions, for the header of every benchmark."""
    import numpy

    import atommatch

    env = {
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "rayon_threads": os.environ.get("RAYON_NUM_THREADS", "all"),
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "atommatch": getattr(atommatch, "__version__", "dev"),
        "command": " ".join(["python", *sys.argv]),
    }
    try:
        git = ["git", "-C", str(ROOT)]
        rev = subprocess.run([*git, "describe", "--always"], capture_output=True, text=True).stdout.strip()
        # benchmarks/results is excluded: results written earlier in the same run are not
        # a change to the code being measured
        changed = subprocess.run([*git, "status", "--porcelain", "--untracked-files=no", "--", ".",
                                  ":!benchmarks/results"], capture_output=True, text=True).stdout.strip()
        env["atommatch_git"] = rev + ("-dirty" if changed else "")
    except OSError:
        pass
    from importlib.metadata import PackageNotFoundError, version

    for mod in extra:
        try:
            env[mod] = version(mod)
        except PackageNotFoundError:
            env[mod] = "not installed"
    return env


def require_idle(force: bool = False, max_busy: float = 1.0) -> float:
    """Refuse to benchmark on a busy machine.

    Other jobs distort timings (multi-threaded ones most). Returns the 1-minute load
    average; exits if it exceeds `max_busy` (in cores) unless `force`.
    """
    load = os.getloadavg()[0]
    if load > max_busy and not force:
        raise SystemExit(f"machine is busy (1-minute load {load:.1f}); wait, or pass --force to run anyway")
    return load


def parallel_map(f, items, chunksize=8):
    """`[f(x) for x in items]` across processes, for slow reference tools whose results
    (not timings) are needed. `f` must be a module-level function."""
    from concurrent.futures import ProcessPoolExecutor

    items = list(items)
    if len(items) < 2 * chunksize:
        return [f(x) for x in items]
    with ProcessPoolExecutor() as ex:
        return list(ex.map(f, items, chunksize=chunksize))


def print_environment(env: dict) -> None:
    print("# environment")
    for k, v in env.items():
        print(f"#   {k}: {v}")
    print()


def bench(f, repeats=7, min_time=0.05, max_total=60.0):
    """Median time per call of `f` (seconds) and its interquartile range.

    One warm-up call, then `repeats` timed batches. Each batch runs `f` enough times
    to take at least `min_time`, so short calls are not dominated by timer overhead.
    Very slow calls (one call > max_total / repeats) get fewer repeats.
    """
    t = time.perf_counter()
    f()  # warm-up
    first = time.perf_counter() - t
    if first * repeats > max_total:
        repeats = max(1, int(max_total / max(first, 1e-9)))
    n = max(1, int(min_time / max(first, 1e-9)))
    per_call = []
    for _ in range(repeats):
        t = time.perf_counter()
        for _ in range(n):
            f()
        per_call.append((time.perf_counter() - t) / n)
    per_call.sort()
    med = statistics.median(per_call)
    if len(per_call) >= 4:
        q = statistics.quantiles(per_call, n=4)
        iqr = q[2] - q[0]
    else:
        iqr = per_call[-1] - per_call[0]
    return med, iqr


def bench_each(f, items, warmup):
    """Median over `items` of the time of one call `f(item)`, after `f(warmup)`.

    For tools that cache per-structure work (pymatgen caches primitive cells), every
    item must be new to the tool, so that each call is timed once, uncached.
    """
    f(warmup)
    times = []
    for it in items:
        t = time.perf_counter()
        f(it)
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def fmt_time(t: float) -> str:
    if t >= 1:
        return f"{t:.2f} s"
    if t >= 1e-3:
        return f"{t * 1e3:.2f} ms"
    return f"{t * 1e6:.1f} µs"


def save(name: str, env: dict, results: dict) -> Path:
    """Write results as JSON to benchmarks/results/<name>.json."""
    out = ROOT / "benchmarks" / "results"
    out.mkdir(exist_ok=True)
    path = out / f"{name}.json"
    path.write_text(json.dumps({"environment": env, "results": results}, indent=1, default=str))
    return path
