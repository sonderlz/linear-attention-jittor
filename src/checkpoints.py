import hashlib
import json

import numpy as np


def load_snapshot(path):
    with np.load(path, allow_pickle=False) as arrays:
        meta = json.loads(str(arrays["meta"]))
        spec = meta["spec"]
        config = spec["config"]
        weights = {k[7:]: arrays[k] for k in arrays.files if k.startswith("weight/")}
        steps = int(arrays["steps"])
    if not weights or config["attention_type"] not in ("full", "causal-linear"):
        raise ValueError("Invalid checkpoint")
    if meta.get("history") and meta["history"][-1]["steps"] != steps:
        raise ValueError("Inconsistent checkpoint step")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return spec, weights, steps, digest
