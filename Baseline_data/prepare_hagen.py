from pathlib import Path

import numpy as np
import tifffile


HAGEN_DIR = Path(__file__).resolve().parent
RAW_DIR = HAGEN_DIR.parent / "hagen_raw"
MAX_INTENSITY = 1993


def main():
    actin = tifffile.imread(RAW_DIR / "actin-60x-noise2-highsnr.tif")
    mito = tifffile.imread(RAW_DIR / "mito-60x-noise2-highsnr.tif")

    if actin.shape != mito.shape:
        raise ValueError(f"Shape mismatch: actin={actin.shape}, mito={mito.shape}")
    if actin.ndim != 3:
        raise ValueError(f"Expected 3D TIFF stacks, got shape {actin.shape}")
    if actin.shape[0] < 3:
        raise ValueError("Expected at least three frames")

    actin = np.clip(actin, 0, MAX_INTENSITY).astype(np.uint16)
    mito = np.clip(mito, 0, MAX_INTENSITY).astype(np.uint16)

    frame_splits = {
        "train": slice(0, 70),
        "val": slice(70, 85),
        "test": slice(85, 100),
    }

    for split_name, frame_slice in frame_splits.items():
        split_dir = HAGEN_DIR / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(split_dir / "actin.tif", actin[frame_slice])
        tifffile.imwrite(split_dir / "mito.tif", mito[frame_slice])
        print(f"{split_name}: {actin[frame_slice].shape[0]} frames")


if __name__ == "__main__":
    main()
