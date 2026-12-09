"""Replay archived crossover policies from the repository root."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "showcase"))
import build_crossover as archive


def delta(cells, shape, mode):
    return median(
        median(pair["split"] - pair["fused"] for pair in cell["pairs"])
        for cell in cells if (cell["shape"], cell["mode"]) == (shape, mode)
    )


def transfer(device):
    directory = archive.ROOT / "evidence" / f"{device}-colab-2026-12-07"
    groups = defaultdict(dict)
    with (directory / "fp16/timings.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["method"] not in ("custom_split", "custom_fused"):
                continue
            shape = int(row["rows"]), int(row["width"])
            key = shape, row["mode"], int(row["pid"]), int(row["round"])
            arm = row["method"].removeprefix("custom_")
            value = float(row["event_us"])
            assert arm not in groups[key] and row["event_status"] == "resolved"
            assert 0 < value < float("inf")
            groups[key][arm] = value
    cells = defaultdict(dict)
    for (shape, mode, pid, round_id), pair in groups.items():
        assert pair.keys() == {"split", "fused"}
        cells[shape, mode, pid][round_id] = pair
    assert len({pid for _, _, pid in cells}) == 1
    assert {(shape, mode) for shape, mode, _ in cells} == {
        ((rows, width), mode)
        for rows in (1, 16, 128, 1024, 4096)
        for width in (4096, 8192)
        for mode in archive.MODES
    }
    for (shape, mode, pid), pairs in cells.items():
        assert pairs.keys() == set(range(120))
        yield dict(shape=shape, mode=mode, seed=pid, pairs=list(pairs.values()))


def score(label, cells, size, coefficients):
    k, p, launch = coefficients
    print(label)
    for mode in archive.MODES:
        results = defaultdict(list)
        for cell in cells:
            if cell["mode"] != mode:
                continue
            rows, width = cell["shape"]
            advantage = k * size * rows * width - p * max(0, 1 - rows / 36)
            if mode == "eager":
                advantage += launch
            for name, choice in (
                ("model", "fused" if advantage >= 0 else "split"),
                ("row gate", "split" if mode == "graph" and rows < 32 else "fused"),
                ("always split", "split"),
                ("always fused", "fused"),
            ):
                pairs = cell["pairs"]
                gain_split = median(pair["split"] / pair[choice] for pair in pairs)
                gain_fused = median(pair["fused"] / pair[choice] for pair in pairs)
                regret = max(1 / gain_split, 1 / gain_fused) - 1
                results[name].append((regret, gain_split, gain_fused, rows, width, cell["seed"], choice))
        for name, metrics in results.items():
            worst = max(metrics)
            print(f"{mode:5} {name:12} n={len(metrics):2} "
                  f"split/selected={median(m[1] for m in metrics):.4f} "
                  f"fused/selected={median(m[2] for m in metrics):.4f} "
                  f"worst={worst[0]:.2%} at {worst[3:]}")


def main():
    calibration = archive.distributions(archive.CAPTURE)
    small = (1, 4096)
    graph = delta(calibration, small, "graph")
    k = delta(calibration, (128, 4096), "graph") / (4 * 128 * 4096)
    p = (k * 4 * 4096 - graph) / (1 - 1 / 36)
    coefficients = k, p, delta(calibration, small, "eager") - graph
    print("k (us/byte), p (us), eager L (us):", coefficients)
    score("RTX calibration", calibration, 4, coefficients)
    holdout = archive.distributions(
        archive.HOLDOUT, archive.HOLDOUT_FINGERPRINTS, archive.HOLDOUT_SHAPES, "holdout"
    )
    score("RTX holdout", holdout, 4, coefficients)
    for device in ("tesla-t4", "nvidia-l4"):
        score(device, list(transfer(device)), 2, coefficients)


if __name__ == "__main__":
    main()
