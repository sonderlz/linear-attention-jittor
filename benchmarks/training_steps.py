"""Time complete FP32 training updates after warm-up on one CUDA device."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time

import jittor as jt

from src.data import encode, read_images
from src.model import Generator
from src.runtime import configure, write_result
from src.train import pixel_nll
from src.training import RAdam


def sample_memory(stop, samples):
    while not stop.is_set():
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False
        )
        for line in result.stdout.splitlines():
            fields = [value.strip() for value in line.split(",")]
            if len(fields) == 2 and fields[0] == str(os.getpid()) and fields[1].isdigit():
                samples.append(int(fields[1]))
        stop.wait(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["mnist", "cifar10"], required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--attention", choices=["full", "causal-linear"], required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    env = configure("cuda", 1229)
    warmup, measured = 8, 20
    inputs = encode(read_images(args.dataset, args.data, "train", args.batch * (warmup + measured)))
    if len(inputs) != args.batch * (warmup + measured):
        parser.error("Too few images for the requested batch size")
    targets = inputs.shape[1] - 1
    layers = 8 if args.dataset == "mnist" else 16
    model = Generator(attention_type=args.attention, sequence_length=targets, n_layers=layers)
    model.train()
    optimizer = RAdam(model, lr=1e-4)
    samples, steps = [], []
    stop = threading.Event()
    sampler = threading.Thread(target=sample_memory, args=(stop, samples), daemon=True)
    sampler.start()
    try:
        for index in range(warmup + measured):
            jt.set_global_seed(1229 + index)
            chunk = inputs[index * args.batch:(index + 1) * args.batch]
            jt.sync_all(True)
            start = time.perf_counter()
            loss = pixel_nll(model, chunk, targets).mean()
            nll = float(loss.item())
            if not math.isfinite(nll):
                raise ValueError(f"Nonfinite loss at step {index + 1}")
            optimizer.step(loss)
            jt.sync_all(True)
            steps.append(dict(step=index + 1, nll=nll, seconds=time.perf_counter() - start))
    finally:
        stop.set()
        sampler.join()
    median = statistics.median(row["seconds"] for row in steps[warmup:])
    write_result(args.out, dict(environment=env, dataset=args.dataset, attention=args.attention,
        batch=args.batch, layers=layers, targets_per_image=targets, seed=1229, lr=1e-4,
        warmup=warmup, measured=measured, median_step_seconds=median,
        sampled_process_high_water_mib=max(samples, default=None), memory_samples=len(samples),
        steps=steps))
    print(json.dumps({"median_step_seconds": median, "memory_samples": len(samples)}))


if __name__ == "__main__":
    main()
