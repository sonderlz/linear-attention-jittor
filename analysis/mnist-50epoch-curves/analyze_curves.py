#!/usr/bin/env python3
"""Analyze the four completed Jittor MNIST runs and draw their learning curves.

The script only reads the run-level ``metrics.json`` files. It does not import
Jittor or PyTorch, does not need a GPU, and never changes the result files.
Generated figures and summary.json are written below --out-dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = {
    "softmax": {
        "attention": "full",
        "label": "Softmax",
        "color": "#0072B2",
    },
    "linear": {
        "attention": "causal-linear",
        "label": "Causal Linear",
        "color": "#D55E00",
    },
}
SEEDS = (1229, 3407)
LINE_STYLES = {1229: "-", 3407: "--"}
RUN_DIRECTORIES = {
    ("softmax", 1229): "mnist_full_s1229",
    ("softmax", 3407): "mnist_full_s3407",
    ("linear", 1229): "mnist_linear_s1229",
    ("linear", 3407): "mnist_linear_s3407",
}
CHECKPOINT_EPOCHS = (1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50)
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "jittor-4090-50epoch"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Path to results/jittor-4090-50epoch (read only; default: repository results)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory for figures/ and summary.json (default: script directory)",
    )
    return parser.parse_args()


def load_runs(results_dir):
    """Read and validate the four metrics.json files without touching them."""
    runs = {}
    inputs = {}
    for model, model_info in MODELS.items():
        for seed in SEEDS:
            directory = results_dir / RUN_DIRECTORIES[(model, seed)]
            path = directory / "metrics.json"
            raw = path.read_bytes()
            metrics = json.loads(raw)
            history = metrics["history"]
            expected = {
                "dataset": "mnist",
                "seed": seed,
                "train_images": 60000,
                "test_images": 10000,
                "batch": 10,
                "length": 783,
                "lr": 0.0001,
                "device": "cuda",
            }
            for key, value in expected.items():
                if metrics[key] != value:
                    raise ValueError(f"{path}: unexpected {key}: {metrics[key]!r}")
            config = metrics["config"]
            if config.get("attention_type") != model_info["attention"]:
                raise ValueError(f"{path}: unexpected attention config {config!r}")
            if config.get("n_layers") != 8 or config.get("sequence_length") != 783:
                raise ValueError(f"{path}: unexpected model config {config!r}")
            if len(history) != 50 or [row["epoch"] for row in history] != list(range(1, 51)):
                raise ValueError(f"{path}: expected exactly 50 records with epochs 1..50")
            if [row["steps"] for row in history] != [6000 * epoch for epoch in range(1, 51)]:
                raise ValueError(f"{path}: unexpected optimizer-step sequence")
            train = np.asarray([row["train"]["bpd"] for row in history], dtype=np.float64)
            test = np.asarray([row["test"]["bpd"] for row in history], dtype=np.float64)
            if not (np.isfinite(train).all() and np.isfinite(test).all()):
                raise ValueError(f"{path}: non-finite bits/dim value")
            if not ((train > 0).all() and (test > 0).all()):
                raise ValueError(f"{path}: bits/dim must be positive")
            if any(row["train"]["images"] != 60000 or row["train"]["targets"] != 46980000 for row in history):
                raise ValueError(f"{path}: unexpected training target counts")
            if any(row["test"]["images"] != 10000 or row["test"]["targets"] != 7830000 for row in history):
                raise ValueError(f"{path}: unexpected test target counts")
            runs[(model, seed)] = {"train": train, "test": test}
            inputs[f"{model}_s{seed}"] = {
                "metrics": str(path.relative_to(results_dir)).replace("\\", "/"),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
    return runs, inputs


def series_stats(values, prefix):
    """Summary of one 50-epoch series; indices in JSON outputs are 1-based epochs."""
    best = int(np.argmin(values))
    return {
        f"{prefix}_first": float(values[0]),
        f"{prefix}_final": float(values[-1]),
        f"{prefix}_minimum": float(values[best]),
        f"{prefix}_minimum_epoch": best + 1,
        f"{prefix}_mean_last10": float(np.mean(values[-10:])),
        f"{prefix}_improvement_first_to_final": float(values[0] - values[-1]),
        f"{prefix}_improvement_percent": float(100 * (values[0] - values[-1]) / values[0]),
    }


def make_summary(runs, inputs):
    epochs = np.arange(1, 51)
    per_run = {}
    for (model, seed), series in runs.items():
        per_run[f"{model}_s{seed}"] = {
            "attention": MODELS[model]["attention"],
            "seed": seed,
            **series_stats(series["test"], "test"),
            **series_stats(series["train"], "train"),
        }

    seed_means = {}
    final = {}
    for model in MODELS:
        train_both = np.stack([runs[(model, seed)]["train"] for seed in SEEDS])
        test_both = np.stack([runs[(model, seed)]["test"] for seed in SEEDS])
        mean_test = test_both.mean(axis=0)
        mean_train = train_both.mean(axis=0)
        seed_means[model] = {
            "test": [float(x) for x in mean_test],
            "train": [float(x) for x in mean_train],
        }
        final[model] = {
            "per_seed_test_bpd": [float(x) for x in test_both[:, -1]],
            "mean_test_bpd": float(test_both[:, -1].mean()),
            "sample_std_test_bpd": float(test_both[:, -1].std(ddof=1)),
            "range_test_bpd": float(np.ptp(test_both[:, -1])),
            "mean_last10_test_bpd": float(np.mean([a[-10:].mean() for a in test_both])),
            "mean_train_bpd": float(mean_train[-1]),
            "mean_train_minus_test_bpd": float(mean_train[-1] - mean_test[-1]),
            "last10_test_slope_bpd_per_epoch": float(
                np.polyfit(epochs[-10:], mean_test[-10:], 1)[0]
            ),
            "last20_test_slope_bpd_per_epoch": float(
                np.polyfit(epochs[-20:], mean_test[-20:], 1)[0]
            ),
            "last10_train_slope_bpd_per_epoch": float(
                np.polyfit(epochs[-10:], mean_train[-10:], 1)[0]
            ),
        }

    intervals = []
    for start, end in zip(CHECKPOINT_EPOCHS[:-1], CHECKPOINT_EPOCHS[1:]):
        row = {"from_epoch": start, "to_epoch": end}
        for model in MODELS:
            values = seed_means[model]["test"]
            start_value, end_value = values[start - 1], values[end - 1]
            row[model] = {
                "start_bpd": float(start_value),
                "end_bpd": float(end_value),
                "reduction_bpd": float(start_value - end_value),
                "reduction_percent": float(100 * (start_value - end_value) / start_value),
            }
        intervals.append(row)

    summary = {
        "title": "MNIST 50-epoch Jittor training curves: Softmax vs Causal Linear",
        "metric": "bits/dim (lower is better)",
        "protocol": {
            "dataset": "MNIST",
            "train_images": 60000,
            "test_images": 10000,
            "targets_per_image": 783,
            "layers": 8,
            "batch": 10,
            "epochs": 50,
            "optimizer_steps": 300000,
            "optimizer": "RAdam",
            "learning_rate": 0.0001,
            "dtype": "float32",
            "device": "RTX 4090 (as recorded in the submitted results README)",
            "seeds": list(SEEDS),
            "aggregation": "unweighted arithmetic mean of the two seed curves; sample SD uses ddof=1",
        },
        "inputs": inputs,
        "per_run": per_run,
        "seed_mean_curves": seed_means,
        "final_summary": final,
        "linear_minus_softmax_test_bpd": {
            "per_seed": {str(seed): float(final["linear"]["per_seed_test_bpd"][i] - final["softmax"]["per_seed_test_bpd"][i]) for i, seed in enumerate(SEEDS)},
            "mean": float(final["linear"]["mean_test_bpd"] - final["softmax"]["mean_test_bpd"]),
        },
        "interval_test_bpd_reductions": intervals,
    }
    return summary


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")
    ax.tick_params(colors="#333333", labelsize=9)
    ax.grid(axis="y", color="#CCCCCC", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def plot_test_by_run(runs, figures_dir):
    epochs = np.arange(1, 51)
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for model, info in MODELS.items():
        for seed in SEEDS:
            values = runs[(model, seed)]["test"]
            ax.plot(
                epochs,
                values,
                color=info["color"],
                linestyle=LINE_STYLES[seed],
                linewidth=1.8,
                label=f"{info['label']}, seed {seed}",
            )
            ax.scatter(epochs[-1], values[-1], color=info["color"], s=24, zorder=3)
    style_axis(ax)
    ax.set_xlim(1, 52.0)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
    ax.set_xlabel("Training epoch", fontsize=11)
    ax.set_ylabel("Test bits/dim (lower is better)", fontsize=11)
    ax.set_title("MNIST test bits/dim by run — Jittor on RTX 4090", fontsize=13, pad=12)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=9)
    fig.savefig(figures_dir / "fig1_test_bits_per_dim.png", dpi=220, facecolor="white")
    plt.close(fig)


def plot_seed_mean_train_test(runs, summary, figures_dir):
    epochs = np.arange(1, 51)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    for model, info in MODELS.items():
        test_both = np.stack([runs[(model, seed)]["test"] for seed in SEEDS])
        test_mean = np.asarray(summary["seed_mean_curves"][model]["test"])
        train_mean = np.asarray(summary["seed_mean_curves"][model]["train"])
        axes[0].fill_between(
            epochs,
            test_both.min(axis=0),
            test_both.max(axis=0),
            color=info["color"],
            alpha=0.14,
            linewidth=0,
            label=f"{info['label']} — seed range",
        )
        axes[0].plot(epochs, test_mean, color=info["color"], linewidth=2.2, label=f"{info['label']} — test mean")
        axes[1].plot(epochs, train_mean, color=info["color"], linewidth=2.2, label=f"{info['label']} — train mean")
    axes[0].set_title("Test bits/dim (mean; band: seed range)", fontsize=12)
    axes[1].set_title("Training bits/dim (two-seed mean)", fontsize=12)
    for ax in axes:
        style_axis(ax)
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
        ax.set_xlim(1, 50)
        ax.set_xlabel("Training epoch", fontsize=10)
        ax.set_ylabel("bits/dim (lower is better)", fontsize=10)
    axes[0].legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=8)
    axes[1].legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    fig.suptitle("Jittor MNIST learning curves — mean of seeds 1229 and 3407", fontsize=13)
    fig.savefig(figures_dir / "fig2_train_and_test_seed_mean.png", dpi=220, facecolor="white")
    plt.close(fig)


def plot_interval_gains(summary, figures_dir):
    intervals = summary["interval_test_bpd_reductions"]
    labels = [f"{row['from_epoch']}→{row['to_epoch']}" for row in intervals]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 4.8), constrained_layout=True)
    width = 0.38
    for index, (model, info) in enumerate(MODELS.items()):
        values = np.asarray([row[model]["reduction_bpd"] for row in intervals])
        offset = (index - 0.5) * width
        bars = ax.bar(x + offset, values, width, color=info["color"], label=info["label"], edgecolor="none")
        for bar, value in zip(bars, values):
            va = "bottom" if value >= 0 else "top"
            y = value if value >= 0 else value
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y + (0.003 if value >= 0 else -0.003),
                f"{value:+.3f}",
                ha="center",
                va=va,
                fontsize=7.2,
                color="#333333",
            )
    style_axis(ax)
    ax.axhline(0, color="#444444", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Epoch interval", fontsize=11)
    ax.set_ylabel("Reduction in test bits/dim\n(start − end; positive is better)", fontsize=10)
    ax.set_title("Reduction in two-seed mean test bits/dim by epoch interval", fontsize=13, pad=12)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")
    low = min(0.0, min(row[m]["reduction_bpd"] for row in intervals for m in MODELS))
    high = max(row[m]["reduction_bpd"] for row in intervals for m in MODELS)
    ax.set_ylim(low - max(0.02, 0.18 * abs(low)), high + max(0.035, 0.18 * high))
    fig.savefig(figures_dir / "fig3_test_improvement_by_interval.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    results_dir = args.results_dir.resolve()
    out_dir = args.out_dir.resolve()
    if not results_dir.is_dir():
        raise SystemExit(f"Results directory not found: {results_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    runs, inputs = load_runs(results_dir)
    summary = make_summary(runs, inputs)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_test_by_run(runs, figures_dir)
    plot_seed_mean_train_test(runs, summary, figures_dir)
    plot_interval_gains(summary, figures_dir)
    print(f"Read {len(inputs)} metric files from {results_dir}")
    for model in MODELS:
        item = summary["final_summary"][model]
        print(
            f"{MODELS[model]['label']}: epoch-50 seed-mean test bpd "
            f"{item['mean_test_bpd']:.6f}, sample SD {item['sample_std_test_bpd']:.6f}"
        )
    print(f"Wrote summary.json and 3 figures to {out_dir}")


if __name__ == "__main__":
    main()
