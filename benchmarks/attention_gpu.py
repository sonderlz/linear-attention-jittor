import argparse
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import numpy as np


def measure(method, n, batch, figure):
    import jittor as jt
    from src.attention import attention
    from src.kernels import linear
    from src.runtime import configure

    env = configure("cuda")
    rng = np.random.default_rng(1229 if figure else 116)
    times = []
    repeats = 10 if figure else 15
    for i in range(repeats + 5):
        q, k, v, dy = [jt.array(rng.standard_normal((batch, n, 8, 32), dtype=np.float32))
                       for _ in range(4)]
        jt.sync_all(True)
        memory = i == repeats + 4
        if memory:
            jt.flags.profile_memory_enable = 2
        start = time.perf_counter()
        if method in ("full", "original"):
            kind = "full" if method == "full" else "causal-linear"
            y = attention(kind, q, k, v)
        else:
            y = linear(method, q, k, v)
        grads = jt.grad((y * dy).sum(), [q, k, v])
        jt.sync_all(True)
        elapsed = (time.perf_counter() - start) * 1000
        if memory:
            peak = int(jt.get_max_memory_info().split("[!@#div1!@#]")[0])
            jt.flags.profile_memory_enable = 0
        else:
            times.append(elapsed)
        if i in (0, repeats + 3) and not all(np.isfinite(x.numpy()).all() for x in (y, *grads)):
            raise ArithmeticError("Nonfinite output or gradient")
        del q, k, v, dy, y, grads

    median = statistics.median(times[4:])
    if peak <= 0 or not math.isfinite(median):
        raise ArithmeticError("Invalid measurement")
    if figure:
        return dict(status="ok", environment=env, first_ms=times[0], warmup_ms=times[1:4],
                    trials_ms=times[4:], ms_per_sequence=median / batch, peak_var_bytes=peak,
                    peak_var_mib_per_sequence=peak / (2**20 * batch))
    return dict(method=method, n=n, b=batch, first_ms=times[0], warm_ms=times[1:4],
                trials_ms=times[4:], ms=median, peak_mib=peak / 2**20, env=env)


def scan(lengths, budget):
    rows = []
    for n in lengths:
        batch = max(1, 8192 // n)
        order = ("full", "original")
        if (n.bit_length() - 1) % 2 == 0:
            order = order[::-1]
        for method in order:
            kind = "full" if method == "full" else "causal-linear"
            row = dict(kind=kind, length=n, batch=batch, heads=8, dim=32, seed=1229)
            size = batch * 8 * n * n * 4
            if method == "full" and size > budget * 2**20:
                row.update(status="score_exceeds_device", score_bytes=size)
            else:
                cmd = [sys.executable, "-m", "benchmarks.attention_gpu", "--worker",
                       "--method", method, "--length", str(n), "--batch", str(batch)]
                run = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
                if run.returncode == 0:
                    row.update(json.loads(run.stdout.strip().splitlines()[-1]))
                elif re.search("Unable to alloc cuda device memory|cudaErrorMemoryAllocation|"
                               "CUDA out of memory", run.stderr, re.I):
                    row.update(status="oom", exit=run.returncode)
                else:
                    raise RuntimeError(run.stderr[-2000:])
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--figure1", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--budget-mib", type=int, default=24564)
    p.add_argument("--method", choices=["full", "original", "stream", "tile128", "tile512"])
    p.add_argument("--length", type=int, nargs="+")
    p.add_argument("--batch", type=int)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.budget_mib < 1 or (args.length and min(args.length) < 1):
        p.error("Invalid length or memory budget")
    if args.figure1:
        if args.worker or args.method or args.batch is not None:
            p.error("Figure 1 selects both methods and batch sizes")
        rows = scan(args.length or [2**i for i in range(9, 17)], args.budget_mib)
    else:
        if not args.method or len(args.length or []) != 1 or (args.batch or 0) < 1:
            p.error("Provide --method, one --length and --batch")
        rows = measure(args.method, args.length[0], args.batch, args.worker)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        print(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
