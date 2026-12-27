import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import torch
import lpips


def load_stack(path):
    stack = tifffile.imread(path)
    if stack.ndim != 3:
        raise ValueError(f"Expected a grayscale frame stack at {path}, got {stack.shape}")
    return stack


def stack_to_lpips_input(frame, device, data_range):
    image = torch.as_tensor(
        np.asarray(frame, dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    image = image.clamp(0, data_range).div(data_range).mul(2).sub(1)
    return image.unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)


def main():
    parser = argparse.ArgumentParser(
        description="Compute LPIPS on saved iterative evaluation TIFF predictions."
    )
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--t", type=float, required=True)
    parser.add_argument("--steps", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data-range", type=float, default=1993.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    model_root = args.results_root / args.model / f"t_{args.t:.2f}"
    for step_count in args.steps:
        step_suffix = "step" if step_count == 1 else "steps"
        result_dir = model_root / (
            f"t_{args.t:.2f}_iterative_{step_count}{step_suffix}"
        )
        metrics_path = result_dir / "metrics.json"
        if not metrics_path.is_file():
            raise FileNotFoundError(f"Missing metrics file: {metrics_path}")

        metrics = json.loads(metrics_path.read_text())
        for channel in ("actin", "mito"):
            target = load_stack(result_dir / f"target_{channel}.tif")
            prediction = load_stack(result_dir / f"predicted_{channel}.tif")
            if target.shape != prediction.shape:
                raise ValueError(
                    f"{channel} shape mismatch in {result_dir}: "
                    f"target={target.shape}, prediction={prediction.shape}"
                )

            frame_scores = []
            with torch.no_grad():
                for target_frame, predicted_frame in zip(target, prediction):
                    target_input = stack_to_lpips_input(
                        target_frame, device, args.data_range
                    )
                    prediction_input = stack_to_lpips_input(
                        predicted_frame, device, args.data_range
                    )
                    score = lpips_model(target_input, prediction_input)
                    frame_scores.append(float(score.item()))

            metrics[channel]["lpips"] = float(np.mean(frame_scores))
            metrics[channel]["lpips_std"] = float(np.std(frame_scores))
            print(
                f"{args.model} t={args.t:.2f} steps={step_count} "
                f"{channel}: LPIPS={metrics[channel]['lpips']:.6f} "
                f"(frame std={metrics[channel]['lpips_std']:.6f})"
            )

        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
