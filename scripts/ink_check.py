#!/usr/bin/env python3
"""Is surgical ink driving tile scores? Colour test at about 1/16 resolution, one slide at a time, low memory.

Ink pixel: tissue-stain colours keep red at or above green; inks do not. Green or teal: G > R + 12. Blue: B > R + 45 and B > G + 25.
Black: max RGB < 60. A tile counts as inked if at least 2% of its pixels qualify. Writes results/ink_check.json.
"""
import hashlib, json, os, sys
import numpy as np, tifffile
R = __import__("os").environ.get("OWL_ROOT", ".")
lin = np.load(f"{R}/models/linear_cox_uni2h_v2_bg095/linear_cox.npz"); w, b0 = lin["w"].astype(np.float32), float(lin["b"])
mem = dict(np.load(f"{R}/models/linear_cox_uni2h_v2_bg095/prototypes.npz"))
FEAT, BG = f"{R}/data/derived/features/uni2-h_20x_L0_k4000", f"{R}/data/derived/tile_bg"
cases = sorted((f[:-4] for f in os.listdir(FEAT)), key=lambda c: hashlib.sha256(c.encode()).hexdigest())[:int(sys.argv[1])]
def avail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 1e6
rows = []; S = []
SZ0 = 448
for i, c in enumerate(cases):
    if avail() < 13:
        print(json.dumps({"stopped": "low memory", "done": i})); break
    with tifffile.TiffFile(f"{R}/data/raw/images/{c}.tif") as t:
        lv = t.series[0].levels; ds = [lv[0].shape[0] / l.shape[0] for l in lv]
        k = int(np.argmin([abs(d - 16) for d in ds])); im = lv[k].asarray()[..., :3].astype(np.int16); d = ds[k]
    r, g, bl = im[..., 0], im[..., 1], im[..., 2]
    ink = (g > r + 12) | ((bl > r + 45) & (bl > g + 25)) | (im.max(-1) < 60)
    del im, r, g, bl
    I = np.pad(ink.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    z = np.load(f"{FEAT}/{c}.npz"); f = z["feats"].astype(np.float32); xy = z["coords"]
    keep = np.load(f"{BG}/{c}.npy").astype(np.float32) <= 0.95
    f, xy = f[keep], xy[keep]
    s = f @ w + b0
    lab = ((f[:, None, :] - mem["centroids"][None]) ** 2).sum(-1).argmin(1) if len(f) < 5000 else None
    x0 = np.clip((xy[:, 0] / d).astype(int), 0, ink.shape[1]); y0 = np.clip((xy[:, 1] / d).astype(int), 0, ink.shape[0])
    sp = max(1, int(round(SZ0 / d)))
    x1 = np.clip(x0 + sp, 0, ink.shape[1]); y1 = np.clip(y0 + sp, 0, ink.shape[0])
    area = np.maximum((x1 - x0) * (y1 - y0), 1)
    fr = (I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0]) / area
    inked = fr >= 0.02
    zs = (s - s.mean()) / max(float(s.std()), 1e-6)
    rows.append({"case": c, "n": int(len(s)), "slide_score": float(s.mean()), "ink_tiles": float(inked.mean()), "z_inked": float(zs[inked].mean()) if inked.sum() >= 10 else None,
                 "score_all": float(s.mean()), "score_no_ink": float(s[~inked].mean()) if (~inked).any() else float(s.mean()), "corr_inkfrac": float(np.corrcoef(s, fr)[0, 1]) if fr.std() > 0 else None,
                 "cluster_ink": [float(inked[lab == q].mean()) if (lab == q).sum() >= 5 else None for q in range(16)], "cluster_share": [float((lab == q).mean()) for q in range(16)]})
    del ink, I, f, s
    if (i + 1) % 20 == 0:
        print(json.dumps({"done": i + 1, "avail": round(avail(), 1)}), flush=True)
json.dump(rows, open(f"{R}/results/ink_check.json", "w"))
a = lambda k: [r[k] for r in rows if r[k] is not None]
y = np.array(a("score_all")); n = np.array(a("score_no_ink"))
print(json.dumps({"result": "ink_check", "n": len(rows), "median_ink_share": round(float(np.median(a("ink_tiles"))), 4), "mean_ink_share": round(float(np.mean(a("ink_tiles"))), 4), "z_inked_mean": round(float(np.mean(a("z_inked"))), 3), "slides_with_z": len(a("z_inked")),
  "corr_slide_score_vs_ink_share": round(float(np.corrcoef(y, a("ink_tiles"))[0, 1]), 3), "score_change_if_ink_removed_mean_abs": round(float(np.mean(np.abs(y - n))), 4), "corr_with_without_ink": round(float(np.corrcoef(y, n)[0, 1]), 5),
  "slide_score_sd": round(float(y.std()), 3), "cluster_ink_mean": [None if not [r["cluster_ink"][q] for r in rows if r["cluster_ink"][q] is not None] else round(float(np.mean([r["cluster_ink"][q] for r in rows if r["cluster_ink"][q] is not None])), 3) for q in range(16)]}))
