import argparse
import math
from pathlib import Path
import statistics
import time

import numpy as np

from src.checkpoints import load_snapshot


def choose(logits, rng):
    weights, means, raw = np.split(logits, 3, axis=-1)
    probs = np.exp(weights - weights.max(1, keepdims=True))
    cdf = np.cumsum(probs.astype(np.float64), axis=-1)
    component = (cdf < rng.random((len(logits), 1)) * cdf[:, -1:]).sum(-1)
    index = np.arange(len(logits)), component
    z = raw[index]
    scales = np.maximum(z, 0) + np.expm1(np.minimum(z, 0)) + 1.0001
    values = means[index] + scales * rng.logistic(size=len(logits))
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite sample")
    return np.rint((np.clip(values, -1., 1.) + 1.) * 127.5).astype(np.int32)


def advance(model, token, position, state):
    import jittor as jt

    logits, state = model.next_logits(jt.array(np.ascontiguousarray(token)), position, state)
    tensors = [v for pair in state for v in pair]
    for tensor in tensors:
        tensor.stop_fuse()
    jt.sync([logits, *tensors], True)
    return logits, state


def generate(model, method, batch, seed):
    import jittor as jt

    rng = np.random.default_rng(seed)
    pixels = np.zeros((batch, 784), dtype=np.int32)
    state = None
    for pos in range(783):
        if method == "full-uncached":
            logits = model(jt.array(np.ascontiguousarray(pixels[:, :pos + 1])))[:, -1]
        else:
            logits, state = advance(model, pixels[:, pos], pos, state)
        pixels[:, pos + 1] = choose(logits.numpy(), rng)
    jt.sync_all(True)
    return pixels.astype(np.uint8)


def save_grid(pixels, path):
    from PIL import Image

    pixels = pixels[:64]
    cols = min(8, len(pixels))
    rows = (len(pixels) + cols - 1) // cols
    grid = np.zeros((rows * 29 - 1, cols * 29 - 1), dtype=np.uint8)
    for i, img in enumerate(pixels):
        y, x = divmod(i, cols)
        grid[29*y:29*y+28, 29*x:29*x+28] = img.reshape(28, 28)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).resize((grid.shape[1]*4, grid.shape[0]*4), Image.Resampling.NEAREST).save(path)


def evaluate(model, data, batch):
    from src.data import encode, read_images
    from src.train import pixel_nll

    images = encode(read_images("mnist", data, "test"))
    scores = []
    for start in range(0, len(images), batch):
        loss = pixel_nll(model, images[start:start + batch], 783).numpy()
        if not np.isfinite(loss).all():
            raise ArithmeticError("Nonfinite loss")
        scores.extend(loss.mean(1, dtype=np.float64) / math.log(2))
    return dict(images=len(scores), targets=len(scores) * 783, bpd=math.fsum(scores) / len(scores))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--method", choices=["evaluate", "linear-rnn", "full-kv", "full-uncached"], required=True)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--data", type=Path)
    p.add_argument("--samples", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    if args.batch < 1 or (args.method == "evaluate" and (args.data is None or args.samples)):
        p.error("Check batch, data and sample arguments")
    spec, weights, steps, sha = load_snapshot(args.checkpoint)
    cfg = spec["config"]
    if spec["dataset"] != "mnist" or cfg["sequence_length"] != 783:
        p.error("Expected an MNIST checkpoint")
    if args.method != "evaluate" and (args.method == "linear-rnn") != (cfg["attention_type"] == "causal-linear"):
        p.error("Attention type does not match the generation method")

    import jittor as jt
    from src.model import Generator
    from src.runtime import configure, write_result

    env = configure(args.device, 1229)
    model = Generator(**cfg)
    model.import_weights(weights)
    model.eval()
    result = dict(environment=env, spec=spec, checkpoint_sha256=sha, steps=steps,
                  method=args.method, batch=args.batch)
    with jt.no_grad():
        if args.method == "evaluate":
            result.update(evaluate(model, args.data, args.batch))
        else:
            times = []
            for trial in (-1, 0, 1, 2):
                jt.sync_all(True)
                start = time.perf_counter()
                imgs = generate(model, args.method, args.batch, 9300 + trial)
                times.append(time.perf_counter() - start)
                if trial == 0 and args.samples:
                    save_grid(imgs, args.samples)
            result.update(first_pixel=0, tokens_generated=783, sample_seed=9300,
                          warmup_seconds=times[:1], seconds=times[1:],
                          median_images_s=statistics.median(args.batch / t for t in times[1:]))
    write_result(args.out, result)


if __name__ == "__main__":
    main()
