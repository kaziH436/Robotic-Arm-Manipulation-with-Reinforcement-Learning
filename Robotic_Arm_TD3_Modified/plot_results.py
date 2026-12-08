"""Compare common metrics, not incompatible reward scales."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.window < 1:
        parser.error("Window must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = []
    for run in args.runs:
        with (run / "training.csv").open() as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"No training rows in {run}")
        datasets.append((run.name, rows))
    for metric, ylabel in [
        ("dense_return", "Dense return (common reference)"),
        ("success", "Success rate (ever opened)"),
        ("mean_action_change", "Mean squared arm action change"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for label, rows in datasets:
            y = np.array([float(row[metric]) for row in rows])
            x = np.array([int(row["episode"]) for row in rows])
            w = min(args.window, len(y))
            avg = np.convolve(y, np.ones(w)/w, mode="valid")
            ax.plot(x[w-1:], avg, label=label)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(args.output / f"{metric}.png", dpi=160)
        plt.close(fig)
    print(f"Saved three figures in {args.output}")

if __name__ == "__main__":
    main()
