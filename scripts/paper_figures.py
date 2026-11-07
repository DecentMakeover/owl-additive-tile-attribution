#!/usr/bin/env python3
"""Image figures for the CVPath paper (CPU, small): prototype mosaics and two held-out case examples.

Reads results/paper/{cv.json, prototypes.json, prototype_members.npz} from paper_analysis.py.
Writes results/paper/prototypes.pdf/png and results/paper/examples.pdf/png. Prints one JSON line.
"""
import csv
import json
import os

import numpy as np
import tifffile
import zarr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = __import__("os").environ.get("OWL_ROOT", ".")
FEAT = os.path.join(R, "data/derived/features/uni2-h_20x_L0_k4000")
BG_T = float(os.environ.get("OWL_BG_T", "0.95"))
P = os.path.join(R, "results/paper" if BG_T >= 1.0 else f"results/paper_bg{BG_T:g}")
TILE = 448  # L0 px (0.2425 um/px) -> shown downsampled


class Slide:
    def __init__(self, case):
        self.store = tifffile.imread(os.path.join(R, "data/raw/images", f"{case}.tif"), aszarr=True)
        z = zarr.open(self.store, mode="r")
        self.lv = [z[k] for k in sorted(z.array_keys(), key=int)]

    def tile(self, x, y):
        return np.asarray(self.lv[0][y:y + TILE, x:x + TILE, :3])[::2, ::2]

    def thumb(self, level):
        return np.asarray(self.lv[level][:, :, :3])


def main():
    cv = json.load(open(os.path.join(P, "cv.json")))
    cases = cv["cases"]
    protos = json.load(open(os.path.join(P, "prototypes.json")))
    mem = np.load(os.path.join(P, "prototype_members.npz"))
    coords = {}

    import sys
    sys.path.insert(0, os.path.join(R, "scripts"))
    import paper_analysis as pa
    _, bags, coord_lists, t, e = pa.load()

    def coord(ci, ti):
        return coord_lists[ci][ti]

    # ---- prototype mosaic: 3 most risk-increasing and 3 most risk-decreasing clusters, 6 tiles each
    sel = protos[:3] + protos[-3:]
    fig, axs = plt.subplots(6, 6, figsize=(6.6, 6.9))
    rng = np.random.default_rng(1)
    for r, p in enumerate(sel):
        m = np.nonzero(mem["labels"] == p["cluster"])[0]
        # strongest members by contribution in the cluster's direction, sampled from the top quartile
        order = m[np.argsort(-mem["contrib"][m])] if p["mean_contribution"] > 0 else m[np.argsort(mem["contrib"][m])]
        pick = rng.choice(order[: max(6, len(order) // 4)], 6, replace=False)
        for k, j in enumerate(pick):
            ci, ti = int(mem["case_idx"][j]), int(mem["tile_idx"][j])
            x, y = coord(ci, ti)
            s = Slide(cases[ci]); axs[r, k].imshow(s.tile(int(x), int(y))); s.store.close()
            axs[r, k].set_xticks([]); axs[r, k].set_yticks([])
        sign = "risk-increasing" if p["mean_contribution"] > 0 else "risk-decreasing"
        axs[r, 0].set_ylabel(f"P{p['cluster']}\n{sign}\n{p['mean_contribution']:+.2f}", fontsize=7)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(P, "prototypes.pdf")); fig.savefig(os.path.join(P, "prototypes.png"), dpi=200); plt.close(fig)

    # ---- two held-out examples: highest-risk event case and lowest-risk censored case (repeat-0 OOF)
    lab = {}
    for r in csv.DictReader(open(os.path.join(R, "data/raw/labels/training_labels.csv"))):
        lab[r["case_id"].removesuffix(".tif")] = (float(r["follow_up_years"]), int(r["event"]))
    oof = np.array(cv["oof_rep0"])
    ev = np.array([lab[c][1] for c in cases])
    hi = int(np.argmax(np.where(ev == 1, oof, -np.inf)))
    lo = int(np.argmin(np.where((ev == 0) & (np.array([lab[c][0] for c in cases]) > 8), oof, np.inf)))
    from paper_analysis import fit_linear, folds  # same recipe/folds as the CV figures
    X = np.stack([b.astype(np.float32).mean(0) for b in bags])
    f0 = folds(e, 5, 0)
    fig = plt.figure(figsize=(6.8, 4.6))
    for row, ci in enumerate((hi, lo)):
        tr = np.nonzero(f0 != f0[ci])[0]
        w, b = fit_linear(X[tr], t[tr], e[tr])
        s_tiles = bags[ci].astype(np.float32) @ w + b
        c = cases[ci]; xy = coord_lists[ci]
        sl = Slide(c); lvl = 3 if len(sl.lv) > 3 else len(sl.lv) - 1
        th = sl.thumb(lvl); scale = 4 ** lvl
        heat = np.full(th.shape[:2], np.nan)
        ranks = np.argsort(np.argsort(s_tiles)) / max(1, len(s_tiles) - 1)
        sz = max(3, 3 * TILE // scale)
        for (x, y), v in zip(xy, ranks):
            heat[y // scale:y // scale + sz, x // scale:x // scale + sz] = v
        ax = fig.add_axes([0.01, 0.52 - row * 0.5, 0.40, 0.44])
        ax.imshow(th); ax.imshow(heat, cmap="coolwarm", alpha=0.6, vmin=0, vmax=1, interpolation="nearest"); ax.axis("off")
        yrs, evt = lab[c]
        ax.set_title(f"{'event at' if evt else 'censored at'} {yrs:.1f} y; held-out risk rank "
                     f"{int((oof < oof[ci]).mean() * 100)}th pct", fontsize=7)
        top, bot = np.argsort(-s_tiles)[:4], np.argsort(s_tiles)[:4]
        for k, j in enumerate(list(top) + list(bot)):
            a = fig.add_axes([0.43 + (k % 4) * 0.142, 0.75 - row * 0.5 - (k // 4) * 0.23, 0.135, 0.2])
            a.imshow(sl.tile(int(xy[j][0]), int(xy[j][1]))); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_edgecolor("#d7301f" if k < 4 else "#2b8cbe"); sp.set_linewidth(2)
        sl.store.close()
    fig.savefig(os.path.join(P, "examples.pdf")); fig.savefig(os.path.join(P, "examples.png"), dpi=200); plt.close(fig)
    print(json.dumps({"result": "paper_figures", "high_case": cases[hi], "low_case": cases[lo],
                      "protos_shown": [p["cluster"] for p in sel]}))


if __name__ == "__main__":
    main()
