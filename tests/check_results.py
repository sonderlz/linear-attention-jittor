import json
import math
from pathlib import Path
from statistics import median
import unittest


ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class ResultsTest(unittest.TestCase):
    def test_mnist(self):
        evaluation = read("mnist-4090/evaluation.json")["runs"]
        by_key = {(x["epoch"], x["run"]): x for x in evaluation}
        self.assertEqual(len(by_key), 8)
        self.assertEqual(len(evaluation), 8)
        for epoch in (20, 50):
            for model in ("full", "linear"):
                for seed in (1229, 3407):
                    run = f"mnist_{model}_s{seed}"
                    record = read(f"jittor-4090-{epoch}epoch/{run}/metrics.json")
                    self.assertEqual(record["seed"], seed)
                    self.assertEqual(record["config"]["attention_type"],
                                     "full" if model == "full" else "causal-linear")
                    self.assertEqual(len(record["history"]), epoch)
                    for i, row in enumerate(record["history"], 1):
                        self.assertEqual((row["epoch"], row["steps"]), (i, 6000 * i))
                        for split, count in (("train", 60000), ("test", 10000)):
                            self.assertEqual(row[split]["targets"], count * 783)
                            self.assertTrue(math.isfinite(row[split]["bpd"]))
                    measured = by_key[epoch, run]
                    self.assertEqual(measured["targets"], 7830000)
                    self.assertAlmostEqual(measured["bpd"], record["history"][-1]["test"]["bpd"],
                                           delta=1e-5)
        generation = read("mnist-4090/generation.json")["runs"]
        self.assertEqual(len(generation), 20)
        combinations = set()
        for row in generation:
            epoch, method, batch = row["epoch"], row["method"], row["batch"]
            name = "linear" if method == "linear-rnn" else "full"
            self.assertEqual(row["run"], f"mnist_{name}_s1229")
            ref = by_key[epoch, row["run"]]
            for field in ("checkpoint_sha256", "weights_sha256"):
                self.assertEqual(row.get(field), ref.get(field))
            self.assertEqual(row["tokens_generated"], 783)
            self.assertEqual(len(row["warmup_seconds"]), 1)
            self.assertEqual(len(row["seconds"]), 3)
            self.assertAlmostEqual(row["median_images_s"], median(batch / t for t in row["seconds"]))
            combinations.add((epoch, method, batch))
        self.assertEqual(combinations, {(ep, method, batch) for ep in (20, 50)
                                        for method in ("full-uncached", "full-kv", "linear-rnn")
                                        for batch in ((1, 10) if method == "full-uncached" else (1, 10, 128, 500))})

    def test_scan(self):
        rows = read("figure1/scan.json")
        self.assertEqual(len(rows), 16)
        self.assertEqual({(r["kind"], r["length"]) for r in rows},
                         {(m, 2**i) for m in ("full", "causal-linear") for i in range(9, 17)})
        for row in rows:
            n, batch = row["length"], row["batch"]
            self.assertEqual(batch, max(1, 8192 // n))
            if row["kind"] == "full" and n >= 16384:
                self.assertEqual(row["status"], "oom" if n == 16384 else "score_exceeds_device")
            else:
                self.assertEqual(row["status"], "ok")
                self.assertEqual(len(row["trials_ms"]), 10)
                self.assertAlmostEqual(row["ms_per_sequence"], median(row["trials_ms"]) / batch)
                self.assertAlmostEqual(row["peak_var_mib_per_sequence"], row["peak_var_bytes"] / 2**20 / batch)

    def test_kernels(self):
        rows = read("profiling/kernels.json")["runs"]
        self.assertEqual(len({(x["method"], x["n"], x["b"]) for x in rows}), 34)
        for row in rows:
            self.assertGreater(row["peak_mib"], 0)
            self.assertEqual(len(row["trials_ms"]), 15)
            self.assertAlmostEqual(row["ms"], median(row["trials_ms"]))
        checks = read("profiling/gradient-checks.json")
        for variant, count in (("stream", 4), ("tile128", 12), ("tile512", 12)):
            self.assertEqual(len(checks[variant]), count)
            for case in checks[variant]:
                self.assertEqual(set(case["max_abs"]), {"y", "dq", "dk", "dv"})
                self.assertLess(max(case["max_abs"].values()), 3e-5)

    def test_profiles(self):
        hashes = {}
        initial = {}
        order = {}
        for filename in ("training", "framework-steps", "framework-generation"):
            data = read(f"profiling/{filename}.json")
            trials = set()
            for row in data["runs"]:
                ds = row.get("ds", row.get("dataset"))
                key = ds, row["variant"] == "full"
                if filename == "training":
                    self.assertEqual(initial.setdefault(ds, row["initial"]), row["initial"])
                else:
                    self.assertEqual(hashes.setdefault(key, row["sha256"]), row["sha256"])
                trials.add((ds, row.get("impl"), row["variant"], row.get("rep", row.get("trial"))))
                if filename == "framework-generation":
                    self.assertEqual(len(row["trials"]), 3)
                    self.assertAlmostEqual(row["images_s"], median(row["batch"] / x["seconds"]
                                                                  for x in row["trials"]))
                else:
                    self.assertEqual(order.setdefault(ds, row["order_sha"]), row["order_sha"])
                    self.assertEqual(len(row["steps"]), 38)
                    self.assertEqual(data["warmup"], 8)
                    self.assertAlmostEqual(row["ms"], 1000 * median(x[1] + x[2] for x in row["steps"][8:]))
            self.assertEqual(len(trials), 20 if filename == "framework-generation" else 30)
        for row in read("mnist-4090/evaluation.json")["runs"]:
            if row["epoch"] == 20 and row["run"].endswith("s1229"):
                self.assertEqual(row["checkpoint_sha256"], hashes["mnist", "full" in row["run"]])


if __name__ == "__main__":
    unittest.main()
