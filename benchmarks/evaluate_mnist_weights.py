"""Evaluate both published MNIST checkpoints using the Jittor pixel generator."""
import argparse
import math
from pathlib import Path
import sys
import time
import jittor as jt
import numpy as np
from src.data import encode, read_images
from src.model import Generator
from src.runtime import configure, write_result
from src.train import pixel_nll

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mnist", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baseline-dir", type=Path, default=Path("baselines/pytorch"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--batch", type=int, default=10)
    args = p.parse_args()
    if args.batch < 1:
        p.error("--batch must be positive")
    env = configure(args.device)
    sys.path.insert(0, str(args.baseline_dir.resolve()))
    import experiment as baseline
    baseline.verify_sources()
    images = encode(read_images("mnist", args.mnist, "test"))
    assert images.shape == (10000, 784)
    rows = []
    for kind, filename in [("full", "full_author.pt"), ("causal-linear", "linear_author.pt")]:
        weights = args.weights / filename
        state, config, _ = baseline.load_checkpoint(weights, kind)
        model = Generator(**config)
        model.import_weights({k: v.numpy() for k, v in state.items()})
        model.eval()
        total = 0.
        count = 0
        start = time.perf_counter()
        with jt.no_grad():
            for idx in range(0, len(images), args.batch):
                chunk = images[idx:idx + args.batch]
                values = pixel_nll(model, chunk, 783).numpy()
                if values.shape != (len(chunk), 783) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid pixel losses for batch starting at {idx}")
                total += float(values.sum(dtype=np.float64))
                count += values.size
        row = dict(kind=kind, weights_sha256=baseline.sha256(weights), images=len(images),
                   targets=count, sum_nll=total, bpd=total / (count * math.log(2)),
                   elapsed_seconds=time.perf_counter()-start)
        rows.append(row)
        print(row, flush=True)
        del model
        jt.gc()
    write_result(args.out, dict(environment=env, split="MNIST test", batch=args.batch, cases=rows))

if __name__ == "__main__":
    main()
