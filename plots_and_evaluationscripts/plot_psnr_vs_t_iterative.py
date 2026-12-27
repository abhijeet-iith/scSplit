import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


MODELS = {
    "actin_bt_010": "actin",
    "actin_bt_020": "actin",
    "actin_bt_040": "actin",
    "mito_bt_010": "mito",
    "mito_bt_020": "mito",
    "mito_bt_040": "mito",
}
T_VALUES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)


def load_psnr_points(results_root, model_name, channel):
    points = []
    model_root = results_root / model_name
    for t_value in T_VALUES:
        t_text = f"{t_value:.2f}"
        metrics_path = (
            model_root
            / f"t_{t_text}"
            / f"t_{t_text}_iterative_1step"
            / "metrics.json"
        )
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
        metrics = json.loads(metrics_path.read_text())
        points.append((t_value, metrics[channel]["psnr"]))
    return points


def write_csv(points, output_path):
    with output_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["t", "psnr"])
        for t_value, psnr in points:
            writer.writerow([f"{t_value:.2f}", f"{psnr:.8f}"])


def plot_psnr(model_name, channel, points, output_path):
    figure, axis = plt.subplots(figsize=(10, 7), constrained_layout=True)
    t_values = [point[0] for point in points]
    psnr_values = [point[1] for point in points]
    axis.plot(t_values, psnr_values, marker="o", linewidth=2)
    axis.set_title(f"{model_name}: {channel.capitalize()} PSNR vs t")
    axis.set_xlabel("t")
    axis.set_ylabel("PSNR (dB)")
    axis.set_xticks(T_VALUES)
    axis.grid(True, alpha=0.3)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="Create per-model PSNR-vs-t plots and CSVs for 1-step evaluation."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("evaluation_bt_results_xt_tb"),
    )
    args = parser.parse_args()

    for model_name, channel in MODELS.items():
        model_root = args.results_root / model_name
        if not model_root.is_dir():
            raise FileNotFoundError(f"Missing model result directory: {model_root}")
        points = load_psnr_points(args.results_root, model_name, channel)
        write_csv(points, model_root / f"{model_name}_{channel}_psnr_vs_t.csv")
        plot_psnr(
            model_name,
            channel,
            points,
            model_root / f"{model_name}_{channel}_psnr_vs_t.png",
        )
        print(f"Saved {model_name} {channel} PSNR plot and CSV")


if __name__ == "__main__":
    main()
