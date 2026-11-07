#!/usr/bin/env python3
"""Do tile scores depend on distance from the tissue edge? One slide at a time, low memory, stops if free memory is low.

Layer 1 = tiles touching non-tissue on the tile grid, layer n = n-th erosion. Uses stored tiles and the final linear model.
Writes results/edge_check.json. Scores are compared within slide (s minus slide mean, in slide s.d.).
"""
import ast, hashlib, json, os, sys
import numpy as np, tifffile
R = __import__("os").environ.get("OWL_ROOT", ".")
src = open(f"{R}/algorithm/owl_pipeline.py").read()
ns = {"np": np, "tifffile": tifffile, "os": os}
for n in ast.parse(src).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("tiff_mpp", "read_mask"):
        exec(ast.get_source_segment(src, n), ns)
read_mask = ns["read_mask"]
lin = np.load(f"{R}/models/linear_cox_uni2h_v2_bg095/linear_cox.npz"); w, b0 = lin["w"].astype(np.float32), float(lin["b"])
FEAT, BG = f"{R}/data/derived/features/uni2-h_20x_L0_k4000", f"{R}/data/derived/tile_bg"
cases = sorted((f[:-4] for f in os.listdir(FEAT)), key=lambda c: hashlib.sha256(c.encode()).hexdigest())[:int(sys.argv[1])]
BINS = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 10 ** 6)]
TILE_UM, MPP = 108.64, 0.2425


def avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return int(l.split()[1]) / 1e6


def layers(g):
    out = np.zeros(g.shape, np.int32); cur = g.copy(); k = 0
    while cur.any():
        k += 1
        p = np.pad(cur, 1)
        er = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        out[cur & ~er] = k; cur = er
    return out


rows = []
for i, c in enumerate(cases):
    if avail_gb() < 15:
        print(json.dumps({"stopped": "low memory", "avail_gb": avail_gb(), "done": i})); break
    mask, mpp, _ = read_mask(f"{R}/data/raw/tissue_masks/{c}_tissue.tif")
    bx = max(1, int(round(TILE_UM / mpp)))
    h, wd = (mask.shape[0] // bx) * bx, (mask.shape[1] // bx) * bx
    g = mask[:h, :wd].reshape(h // bx, bx, wd // bx, bx).mean(axis=(1, 3)) >= 0.5
    del mask
    L = layers(g)
    z = np.load(f"{FEAT}/{c}.npz"); f = z["feats"].astype(np.float32); xy = z["coords"]
    bgf = np.load(f"{BG}/{c}.npy").astype(np.float32); keep = bgf <= 0.95
    if not keep.any():
        keep[:] = True
    s = f[keep] @ w + b0; xy = xy[keep]; bgf = bgf[keep]; del f
    scale = mpp / MPP  # L0 px per mask px, approximate; recovered per slide from the rounding in tile_grid
    iy = np.clip(np.round(xy[:, 1] / (bx * scale)).astype(int), 0, g.shape[0] - 1)
    ix = np.clip(np.round(xy[:, 0] / (bx * scale)).astype(int), 0, g.shape[1] - 1)
    lay = L[iy, ix]
    zs = (s - s.mean()) / max(float(s.std()), 1e-6)
    row = {"case": c, "n": int(len(s)), "slide_score": float(s.mean()), "matched": float((lay > 0).mean()), "bins": {}, "corr_depth": None, "corr_bg": float(np.corrcoef(s, bgf)[0, 1])}
    ok = lay > 0
    if ok.sum() > 50:
        row["corr_depth"] = float(np.corrcoef(zs[ok], np.log(lay[ok]))[0, 1])
    for a, b in BINS:
        m = (lay >= a) & (lay <= b)
        row["bins"][f"{a}-{b}"] = {"frac": float(m.mean()), "z": float(zs[m].mean()) if m.sum() >= 10 else None, "bg": float(bgf[m].mean()) if m.sum() >= 10 else None}
    rows.append(row)
    if (i + 1) % 25 == 0:
        print(json.dumps({"done": i + 1, "avail_gb": round(avail_gb(), 1)}), flush=True)
    del L, g, s, z
json.dump(rows, open(f"{R}/results/edge_check.json", "w"))
print(json.dumps({"result": "edge_check", "n": len(rows), "matched": round(float(np.mean([r["matched"] for r in rows])), 4)}))
