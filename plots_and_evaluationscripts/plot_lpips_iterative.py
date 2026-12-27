import argparse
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
STEPS = (1, 5, 10, 20)


def load_model_metrics(results_root, model_name):
    time_value = f"{int(model_name[-3:]) / 100:.2f}"
    results = {}
    for step_count in STEPS:
        step_suffix = "step" if step_count == 1 else "steps"
        metrics_path = (
            results_root
            / model_name
            / f"t_{time_value}"
            / f"t_{time_value}_iterative_{step_count}{step_suffix}"
            / "metrics.json"
        )
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing metrics file: {metrics_path}")
        metrics = json.loads(metrics_path.read_text())
        for channel in ("actin", "mito"):
            if "lpips" not in metrics.get(channel, {}):
                raise KeyError(f"LPIPS missing for {channel} in {metrics_path}")
        results[step_count] = metrics
    return results


def plot_channel(results_root, channel, output_dir):
    figure, axis = plt.subplots(figsize=(10, 7), constrained_layout=True)
    model_names = [
        name for name, primary_channel in MODELS.items()
        if primary_channel == channel
    ]
    for model_name in model_names:
        metrics_by_steps = load_model_metrics(results_root, model_name)
        values = [
            metrics_by_steps[step][channel]["lpips"]
            for step in STEPS
        ]
        axis.plot(STEPS, values, marker="o", linewidth=2, label=model_name)

    axis.set_title(f"{channel.capitalize()} LPIPS vs number of steps")
    axis.set_xlabel("Number of iterative steps")
    axis.set_ylabel("LPIPS (lower is better)")
    axis.set_xticks(STEPS)
    axis.grid(True, alpha=0.3)
    axis.legend(title="BT model")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{channel}_lpips_vs_steps.png"
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    print(f"Saved {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot primary-channel LPIPS against iterative step count."
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="XT-B or XT-TB iterative evaluation results directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Plot output directory; defaults to <results-root>/plots/lpips.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or args.results_root / "plots" / "lpips"
    for channel in ("actin", "mito"):
        plot_channel(args.results_root, channel, output_dir)


if __name__ == "__main__":
    main()
