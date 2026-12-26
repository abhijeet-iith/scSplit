from pathlib import Path

import numpy as np
import tifffile


HAGEN_DIR = Path(__file__).resolve().parent
BT_DIR = HAGEN_DIR.parent / "hagen_bt"
BT_LEVELS = {
    "bt_040": 0.40,
}
SPLITS = ("train", "val", "test")


def make_mixture(dominant, contaminating, t):
    mixture = (1.0 - t) * dominant.astype(np.float32) + t * contaminating.astype(np.float32)
    return np.rint(np.clip(mixture, 0, 1993)).astype(np.uint16)


def main():
    for split in SPLITS:
        split_dir = HAGEN_DIR / split
        actin = tifffile.imread(split_dir / "actin.tif")
        mito = tifffile.imread(split_dir / "mito.tif")

        if actin.shape != mito.shape:
            raise ValueError(f"Shape mismatch in {split}: actin={actin.shape}, mito={mito.shape}")

        for level_name, t in BT_LEVELS.items():
            mito_bt = make_mixture(mito, actin, t)
            actin_bt = make_mixture(actin, mito, t)

            mito_condition = BT_DIR / f"mito_{level_name}" / split
            actin_condition = BT_DIR / f"actin_{level_name}" / split
            mito_condition.mkdir(parents=True, exist_ok=True)
            actin_condition.mkdir(parents=True, exist_ok=True)

            tifffile.imwrite(mito_condition / "actin.tif", actin)
            tifffile.imwrite(mito_condition / "mito.tif", mito_bt)
            tifffile.imwrite(actin_condition / "actin.tif", actin_bt)
            tifffile.imwrite(actin_condition / "mito.tif", mito)

            print(f"{split} {level_name} t={t}: generated both BT training conditions")


if __name__ == "__main__":
    main()
