import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import threading
import time

import numpy as np

from benchmarks.mnist import advance, choose
from src.checkpoints import load_snapshot
from src.data import encode, read_images


def build_jittor(config, kernel, arrays):
    import jittor as jt
    from src.model import Generator
    from src.runtime import configure
    from src.train import pixel_nll
    from src.training import RAdam

    env = configure("cuda", 1229)
    net = Generator(**config, kernel=kernel)
    if arrays is not None:
        net.import_weights(arrays)
    net.train()
    opt = RAdam(net, lr=1e-4)
    jt.sync_all(True)

    def step(batch, i):
        jt.set_global_seed(1229 + i)
        start = time.perf_counter()
        loss = pixel_nll(net, batch, batch.shape[1] - 1).mean()
        value = loss.item()
        split = time.perf_counter()
        opt.step(loss)
        jt.sync_all(True)
        return value / math.log(2), split - start, time.perf_counter() - split

    def predict(token, i, state):
        logits, state = advance(net, token, i, state)
        return logits.numpy(), state

    return env, net, step, predict, jt.no_grad, lambda: jt.sync_all(True)


def build_torch(config, arrays, recurrent):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baselines" / "pytorch"))
    import experiment as author

    author.configure("cuda", 1229, threads=2)
    env = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
               source=author.verify_sources())
    net = author.build(dict(author.DEFAULT_CONFIG, **config), recurrent=recurrent).to("cuda")
    net.load_state_dict({k: torch.as_tensor(v) for k, v in arrays.items()}, strict=True)
    opt = torch.optim.RAdam(net.parameters(), lr=1e-4)

    def step(batch, i):
        torch.manual_seed(1229 + i)
        torch.cuda.synchronize()
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        pixels = torch.as_tensor(batch, dtype=torch.long, device="cuda")
        logits = net(pixels[:, :-1])
        loss = author.mol_nll(logits, pixels[:, 1:]).mean()
        value = loss.item()
        split = time.perf_counter()
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        return value / math.log(2), split - start, time.perf_counter() - split

    def predict(token, i, state):
        x = torch.tensor(token, dtype=torch.long, device="cuda")
        logits, state = net(x, i=i, memory=state)
        return logits.cpu().numpy(), state

    return env, net, step, predict, torch.no_grad, torch.cuda.synchronize


def generation(net, predict, no_grad, sync, batch, length):
    net.eval()
    rows = []
    with no_grad():
        for trial in (-1, 0, 1, 2):
            rng = np.random.default_rng(9300 + trial)
            state = None
            pixels = np.zeros((batch, length + 1), np.int32)
            model = sampler = 0.
            sync()
            start = time.perf_counter()
            for i in range(length):
                t = time.perf_counter()
                logits, state = predict(pixels[:, i].copy(), i, state)
                split = time.perf_counter()
                pixels[:, i + 1] = choose(logits, rng)
                model += split - t
                sampler += time.perf_counter() - split
            sync()
            rows.append(dict(seconds=time.perf_counter() - start, model_to_host=model, sampler=sampler))
    return dict(batch=batch, length=length, warm=rows[0], trials=rows[1:],
                images_s=statistics.median(batch / x["seconds"] for x in rows[1:]))


def operators(step, data, batch):
    import jittor as jt

    for i in range(8):
        step(data[i * batch:(i + 1) * batch], i)
    with jt.profile_scope() as report:
        step(data[8 * batch:9 * batch], 8)
    rows = [[x[0].split("«")[0] or "fused", int(x[2]), float(x[3])] for x in report[1:]]
    return dict(columns=["operator", "calls", "total_ns"], rows=rows)


def training(net, step, data, batch, backend, initial):
    order = np.random.default_rng(1229).permutation(len(data))
    rows = []
    result = dict(order_sha=hashlib.sha256(order.tobytes()).hexdigest())
    samples = []
    if initial:
        from benchmarks.training_steps import sample_memory
        digest = hashlib.sha256()
        for k, v in sorted(net.state_dict(to="numpy").items()):
            digest.update(k.encode())
            digest.update(v.tobytes())
        result["initial"] = digest.hexdigest()
        stop = threading.Event()
        monitor = threading.Thread(target=sample_memory, args=(stop, samples), daemon=True)
        monitor.start()
    try:
        for i in range(38):
            values = step(data[order[i * batch:(i + 1) * batch]], i)
            if not all(math.isfinite(x) for x in values):
                raise ArithmeticError("Nonfinite training step")
            rows.append(values)
    finally:
        if initial:
            stop.set()
            monitor.join()
    if initial:
        result.update(peak_mib=max(samples, default=None), samples=len(samples))
    if backend == "torch":
        import torch
        result["allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            step(data[order[37 * batch:38 * batch]], 38)
        result["profile"] = [dict(op=e.key, count=e.count, self_cpu_us=e.self_cpu_time_total,
                                  self_device_us=e.self_device_time_total)
                             for e in prof.key_averages() if e.key.startswith("aten::")]
    result.update(steps=rows, warmup=8, step_columns=["bpd", "forward_readback_s", "backward_update_s"],
                  ms=statistics.median(sum(x[1:]) for x in rows[8:]) * 1000)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["jt", "torch"], default="jt")
    p.add_argument("--mode", choices=["train", "operators", "gen"], required=True)
    p.add_argument("--dataset", choices=["mnist", "cifar10"], required=True)
    p.add_argument("--variant", choices=["full", "original", "stream", "tile128", "tile512"], required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--batch", type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    mnist = args.dataset == "mnist"
    full = args.variant == "full"
    generate = args.mode == "gen"
    if args.backend == "torch" and (args.mode == "operators" or args.variant not in ("original", "full")):
        p.error("PyTorch supports full or original in train/gen")
    if generate and (args.variant.startswith("tile") or (args.batch or 0) < 1):
        p.error("Generation requires a positive batch and a recurrent model")
    if not generate and (args.data is None or args.batch is not None):
        p.error("Training requires --data and uses a fixed batch")
    batch = args.batch if generate else (10 if mnist else 1)
    config = dict(attention_type="full" if full else "causal-linear",
                  sequence_length=783 if mnist else 3071, n_layers=8 if mnist else 16)
    arrays = digest = None
    if args.checkpoint:
        spec, arrays, _, digest = load_snapshot(args.checkpoint)
        loaded = dict(spec["config"])
        loaded.pop("kernel", None)
        if loaded != config or spec["dataset"] != args.dataset:
            p.error("Checkpoint configuration mismatch")
    elif generate or args.backend == "torch":
        p.error("Provide a shared Jittor --checkpoint")

    if args.backend == "torch":
        model = build_torch(config, arrays, generate)
    else:
        model = build_jittor(config, "original" if full else args.variant, arrays)
    env, net, step, predict, no_grad, sync = model
    variant = "causal-linear" if args.backend == "torch" and not full else args.variant
    result = dict(env=env, sha256=digest, ds=args.dataset, impl=args.backend,
                  variant=variant, action=args.mode, batch=batch)
    if generate:
        result.update(generation(net, predict, no_grad, sync, batch, config["sequence_length"]))
    else:
        limit = 9 * batch if args.mode == "operators" else None
        data = encode(read_images(args.dataset, args.data, "train", limit))
        if args.mode == "operators":
            result.update(operators(step, data, batch))
        else:
            result.update(training(net, step, data, batch, args.backend, arrays is None))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
