#!/usr/bin/env python3
"""Background-tile audit + filtered CV (CPU).

1. For every stored tile (UNI2-h k4000 set) compute its background fraction from pyramid level 2 (1/16 res,
   a 448-px L0 tile = 28x28 px): a pixel is background if it is bright (min RGB > 215) or unsaturated
   (max-min RGB < 18). Saved to data/derived/tile_bg/<case>.npy (float16, aligned with the feature rows).
2. Diagnose confounding: C-index of the slide-level background fraction alone.
3. Repeated 5x5-fold CV of the linear Cox (same recipe/folds as paper_analysis) using only tiles with
   background fraction <= T, for several T; plus the unfiltered reference.
Writes results/paper/bg_filter_cv.json. Prints one JSON line.
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import tifffile
import zarr
from lifelines.utils import concordance_index

R = __import__("os").environ.get("OWL_ROOT", ".")
FEAT = os.path.join(R, "data/derived/features/uni2-h_20x_L0_k4000")
BG = os.path.join(R, "data/derived/tile_bg")
sys.path.insert(0, os.path.join(R, "scripts"))
import paper_analysis as pa  # noqa: E402  (load, folds, fit_linear)


def bg_for_case(case):
    out = os.path.join(BG, f"{case}.npy")
    if os.path.exists(out):
        return case, np.load(out)
    coords = np.load(os.path.join(FEAT, f"{case}.npz"))["coords"]
    store = tifffile.imread(os.path.join(R, "data/raw/images", f"{case}.tif"), aszarr=True)
    lv2 = zarr.open(store, mode="r")["2"]
    img = np.asarray(lv2[:, :, :3])  # whole level 2 (~1/16 res) in one read
    store.close()
    s = 448 // 16
    fr = np.zeros(len(coords), np.float16)
    for k, (x, y) in enumerate(coords):
        t = img[y // 16:y // 16 + s, x // 16:x // 16 + s].astype(np.int16)
        if t.size == 0:
            fr[k] = 1.0
            continue
        mn, mx = t.min(-1), t.max(-1)
        fr[k] = np.mean((mn > 215) | ((mx - mn) < 18))
    np.save(out, fr)
    return case, fr


def main():
    os.makedirs(BG, exist_ok=True)
    cases, bags, _, t, e = pa.load()
    with Pool(8) as p:
        bg = dict(p.map(bg_for_case, cases))
    fr = [bg[c].astype(np.float32) for c in cases]
    slide_bg = np.array([f.mean() for f in fr])
    res = {"tile_bg_quantiles": [float(q) for q in np.quantile(np.concatenate(fr), [0.5, 0.9, 0.95, 0.99])],
           "frac_tiles_bg_gt_0.5": float(np.mean(np.concatenate(fr) > 0.5)),
           "slide_bg_cindex_as_risk": float(concordance_index(t, -slide_bg, e)),
           "configs": {}}
    for T in (None, 0.8, 0.6, 0.4, 0.25):
        X = np.stack([(b if T is None else b[f <= T]).astype(np.float32).mean(0) if (T is None or (f <= T).any())
                      else b.astype(np.float32).mean(0) for b, f in zip(bags, fr)])
        cidx = []
        for rep in range(5):
            f5 = pa.folds(e, 5, rep)
            for k in range(5):
                tr, te = np.nonzero(f5 != k)[0], np.nonzero(f5 == k)[0]
                w, b = pa.fit_linear(X[tr], t[tr], e[tr])
                cidx.append(concordance_index(t[te], -(X[te] @ w + b), e[te]))
        kept = 1.0 if T is None else float(np.mean(np.concatenate(fr) <= T))
        res["configs"]["none" if T is None else f"bg<={T}"] = {"c_index_mean": float(np.mean(cidx)),
                                                              "c_index_sd": float(np.std(cidx)), "tiles_kept": kept}
        print(json.dumps({"T": T, **res["configs"]["none" if T is None else f"bg<={T}"]}), flush=True)
    os.makedirs(os.path.join(R, "results/paper"), exist_ok=True)
    json.dump(res, open(os.path.join(R, "results/paper/bg_filter_cv.json"), "w"), indent=1)
    print(json.dumps({"result": "bg_filter_cv", **{k: v for k, v in res.items() if k != "configs"}}))


if __name__ == "__main__":
    main()
