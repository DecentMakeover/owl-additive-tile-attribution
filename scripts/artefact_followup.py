#!/usr/bin/env python3
"""Follow-up artefact checks, low memory. (1) Edge drop test: slide score with and without tiles touching the tissue edge.
(2) Montage of tiles flagged by the ink colour rule, to see what the rule actually catches. Writes results/artefact_followup.json and scratch/ink_montage.png."""
import ast, hashlib, json, os, sys
import numpy as np, tifffile, zarr
R = __import__("os").environ.get("OWL_ROOT", ".")
src = open(f"{R}/algorithm/owl_pipeline.py").read()
ns = {"np": np, "tifffile": tifffile, "os": os}
for n in ast.parse(src).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("tiff_mpp", "read_mask"):
        exec(ast.get_source_segment(src, n), ns)
read_mask = ns["read_mask"]
lin = np.load(f"{R}/models/linear_cox_uni2h_v2_bg095/linear_cox.npz"); w, b0 = lin["w"].astype(np.float32), float(lin["b"])
FEAT, BG = f"{R}/data/derived/features/uni2-h_20x_L0_k4000", f"{R}/data/derived/tile_bg"
cases = sorted((f[:-4] for f in os.listdir(FEAT)), key=lambda c: hashlib.sha256(c.encode()).hexdigest())
def avail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 1e6
def layers(g):
    out = np.zeros(g.shape, np.int32); cur = g.copy(); k = 0
    while cur.any():
        k += 1; p = np.pad(cur, 1)
        er = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        out[cur & ~er] = k; cur = er
    return out
TILE_UM, MPP, SZ0 = 108.64, 0.2425, 448
rows = []
for i, c in enumerate(cases[:150]):
    assert avail() > 13, "low memory"
    mask, mpp, _ = read_mask(f"{R}/data/raw/tissue_masks/{c}_tissue.tif")
    bx = max(1, int(round(TILE_UM / mpp))); h, wd = (mask.shape[0] // bx) * bx, (mask.shape[1] // bx) * bx
    g = mask[:h, :wd].reshape(h // bx, bx, wd // bx, bx).mean(axis=(1, 3)) >= 0.5; del mask
    L = layers(g)
    z = np.load(f"{FEAT}/{c}.npz"); f = z["feats"].astype(np.float32); xy = z["coords"]
    keep = np.load(f"{BG}/{c}.npy").astype(np.float32) <= 0.95
    f, xy = f[keep], xy[keep]; s = f @ w + b0; del f
    sc = mpp / MPP
    lay = L[np.clip(np.round(xy[:, 1] / (bx * sc)).astype(int), 0, g.shape[0] - 1), np.clip(np.round(xy[:, 0] / (bx * sc)).astype(int), 0, g.shape[1] - 1)]
    rows.append({"case": c, "all": float(s.mean()), "no_edge": float(s[lay > 1].mean()) if (lay > 1).any() else float(s.mean()), "edge_share": float((lay == 1).mean())})
a = np.array([r["all"] for r in rows]); b = np.array([r["no_edge"] for r in rows])
y = lambda v: np.interp(v, lin["risk_grid"], lin["years_grid"])
res = {"n": len(rows), "mean_abs_change": float(np.abs(a - b).mean()), "p95_abs_change": float(np.percentile(np.abs(a - b), 95)), "slide_sd": float(a.std()), "corr": float(np.corrcoef(a, b)[0, 1]),
       "mean_abs_years_change": float(np.abs(y(a) - y(b)).mean()), "risk_class_changes": int(sum((p < 8.8527) != (q < 8.8527) or (p > 9.4548) != (q > 9.4548) for p, q in zip(y(a), y(b))))}
print(json.dumps(res), flush=True)
json.dump({"edge_drop": res}, open(f"{R}/results/artefact_followup.json", "w"), indent=1)
# ink montage: rule from ink_check.py, 36 flagged tiles from the first 18 slides, two per slide at the highest flagged fraction
tiles = []; meta = []
for c in cases[:18]:
    with tifffile.TiffFile(f"{R}/data/raw/images/{c}.tif") as t:
        lv = t.series[0].levels; ds = [lv[0].shape[0] / l.shape[0] for l in lv]
        k = int(np.argmin([abs(d - 16) for d in ds])); im = lv[k].asarray()[..., :3].astype(np.int16); d = ds[k]
    r_, g_, b_ = im[..., 0], im[..., 1], im[..., 2]
    green = g_ > r_ + 12; blue = (b_ > r_ + 45) & (b_ > g_ + 25); black = im.max(-1) < 60
    I = [np.pad(m.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1) for m in (green | blue | black, green, blue, black)]; del im, r_, g_, b_
    z = np.load(f"{FEAT}/{c}.npz"); xy = z["coords"]; keep = np.load(f"{BG}/{c}.npy").astype(np.float32) <= 0.95; xy = xy[keep]
    x0 = np.clip((xy[:, 0] / d).astype(int), 0, green.shape[1]); y0 = np.clip((xy[:, 1] / d).astype(int), 0, green.shape[0]); sp = max(1, int(round(SZ0 / d)))
    x1 = np.clip(x0 + sp, 0, green.shape[1]); y1 = np.clip(y0 + sp, 0, green.shape[0]); area = np.maximum((x1 - x0) * (y1 - y0), 1)
    fr = [(q[y1, x1] - q[y0, x1] - q[y1, x0] + q[y0, x0]) / area for q in I]
    fl = np.nonzero(fr[0] >= 0.02)[0]
    if not len(fl): continue
    rng = np.random.default_rng(0); pick = rng.choice(fl, min(2, len(fl)), replace=False)
    st = tifffile.imread(f"{R}/data/raw/images/{c}.tif", aszarr=True); za = zarr.open(st, mode="r"); a0 = za["0"] if hasattr(za, "array_keys") else za
    for j in pick:
        xx, yy = int(xy[j, 0]), int(xy[j, 1]); tiles.append(np.asarray(a0[yy:yy + SZ0, xx:xx + SZ0, :3])[::2, ::2]); meta.append({"case": c, "frac": round(float(fr[0][j]), 3), "green": round(float(fr[1][j]), 3), "blue": round(float(fr[2][j]), 3), "black": round(float(fr[3][j]), 3)})
    st.close(); del I, green, blue, black
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
n = len(tiles); fig, ax = plt.subplots(6, 6, figsize=(9, 9.6)); ax = ax.ravel()
for i, a_ in enumerate(ax):
    a_.axis("off")
    if i < n:
        a_.imshow(tiles[i]); m = meta[i]; a_.set_title(f"g{m['green']:.2f} b{m['blue']:.2f} k{m['black']:.2f}", fontsize=6)
fig.tight_layout(pad=0.3); fig.savefig((os.makedirs(f"{R}/scratch", exist_ok=True) or f"{R}/scratch/ink_montage.png"), dpi=110)
print(json.dumps({"montage": n, "meta_mean": {q: round(float(np.mean([m[q] for m in meta])), 3) for q in ("green", "blue", "black")}, "dominant": {q: int(sum(max(("green", "blue", "black"), key=lambda z_: m[z_]) == q for m in meta)) for q in ("green", "blue", "black")}}))
