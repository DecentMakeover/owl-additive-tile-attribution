"""Tissue tile grids from the provided masks (mask = slide level 0 downsampled 16x).

For each case writes data/derived/tiles/<case>.npz with L0 top-left coords:
  coords_20x: 448x448 L0 px boxes (0.2425 mpp -> resize to 224 = ~0.485 mpp), mask block 28x28
  coords_10x: 896x896 L0 px boxes (= 224x224 at pyramid level 1, ~0.97 mpp),  mask block 56x56
Keep a box when >= MIN_TISSUE of its mask block is tissue. Summary -> data/derived/tiles/summary.csv
"""
import csv, os, sys
from multiprocessing import Pool
import numpy as np, tifffile

MIN_TISSUE = 0.5
SCALE = 16
GRIDS = {"20x": 448, "10x": 896}
OUT = "data/derived/tiles"
os.makedirs(OUT, exist_ok=True)


def grid(mask, l0_size):
    b = l0_size // SCALE
    h, w = (mask.shape[0] // b) * b, (mask.shape[1] // b) * b
    frac = mask[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))
    ys, xs = np.nonzero(frac >= MIN_TISSUE)
    return np.stack([xs * l0_size, ys * l0_size], axis=1).astype(np.int32)


def run(case):
    with tifffile.TiffFile(f"data/raw/tissue_masks/{case}_tissue.tif") as t:
        mask = (t.series[0].levels[0].asarray() > 0).astype(np.float32)
    coords = {f"coords_{k}": grid(mask, v) for k, v in GRIDS.items()}
    np.savez_compressed(os.path.join(OUT, f"{case}.npz"), **coords)
    return case, round(float(mask.mean()), 4), *(len(coords[f"coords_{k}"]) for k in GRIDS)


if __name__ == "__main__":
    cases = sorted(f[:-4] for f in os.listdir("data/raw/images") if f.endswith(".tif"))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        rows = sorted(p.map(run, cases))
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case_id", "tissue_frac", "n_20x", "n_10x"]); w.writerows(rows)
    n20 = np.array([r[2] for r in rows]); n10 = np.array([r[3] for r in rows])
    print(len(rows), "cases")
    for name, n in (("20x", n20), ("10x", n10)):
        print(name, "tiles min/median/p90/max/total", n.min(), int(np.median(n)), int(np.percentile(n, 90)), n.max(), n.sum())
    print("largest 20x cases:", [r[0] for r in sorted(rows, key=lambda r: -r[2])[:3]])
