import argparse
from pathlib import Path

import jittor as jt
import numpy as np
import torch

from src.kernels import linear
from src.runtime import configure, write_result
from tests.check_attention import reference


def check(method):
    rng = np.random.default_rng(721)
    lengths = (1, 17, 129, 783) if method == "stream" else (
        1, 63, 64, 65, 127, 128, 129, 511, 512, 513, 783, 1025)
    rows = []
    for n in lengths:
        vals = [rng.standard_normal((2, n, 2, 32), dtype=np.float32) for _ in range(4)]
        refs = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in vals[:3]]
        out = reference("causal-linear", *refs)
        out.backward(torch.tensor(vals[3], dtype=torch.float64))
        expected = [out.detach().numpy()] + [r.grad.numpy() for r in refs]
        inputs = [jt.array(x) for x in vals[:3]]
        y = linear(method, *inputs)
        grads = jt.grad((y * jt.array(vals[3])).sum(), inputs)
        errors = {}
        for name, actual, target in zip(("y", "dq", "dk", "dv"), (y, *grads), expected):
            value = actual.numpy()
            np.testing.assert_allclose(value, target, atol=3e-5, rtol=3e-4)
            errors[name] = float(np.abs(value - target).max())
        rows.append(dict(length=n, max_abs=errors))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    configure("cuda")
    write_result(args.out, {method: check(method) for method in ("stream", "tile128", "tile512")})
