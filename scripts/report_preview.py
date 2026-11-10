#!/usr/bin/env python3
"""Preview the per-case report from stored tiles (CPU only, one slide at a time, no encoder)."""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
R = __import__("os").environ.get("OWL_ROOT", ".")
sys.path.insert(0, f"{R}/algorithm")
import owl_pipeline as owl
M = f"{R}/models/linear_cox_uni2h_v2_bg095"
lin = np.load(f"{M}/linear_cox.npz"); proto = dict(np.load(f"{M}/prototypes.npz"))
cfg = json.load(open(f"{M}/owl_config.json"))
hi, lo = cfg["risk_years"]
for case in sys.argv[1:]:
    slide = owl.Slide(f"{R}/data/raw/images/{case}.tif")
    mask, mpp, _ = owl.read_mask(f"{R}/data/raw/tissue_masks/{case}_tissue.tif")
    scale = mpp / slide.mpp
    ca, size0, b = owl.tile_grid(mask, mpp, slide, cfg["tile_um"])
    z = np.load(f"{R}/data/derived/features/uni2-h_20x_L0_k4000/{case}.npz"); f = z["feats"].astype(np.float32); xy = z["coords"]
    k = np.load(f"{R}/data/derived/tile_bg/{case}.npy").astype(np.float32) <= 0.95
    f, xy = f[k], xy[k]
    s = f @ lin["w"].astype(np.float32) + float(lin["b"])
    risk0 = float(s.mean()); years = float(np.interp(risk0, lin["risk_grid"], lin["years_grid"]))
    risk = "high" if years < hi else ("low" if years > lo else "medium")
    key = {tuple(c): i for i, c in enumerate(ca.tolist())}
    idx = np.array([key[tuple(c)] for c in xy.tolist() if tuple(c) in key])
    use = np.array([tuple(c) in key for c in xy.tolist()])
    print(case, "tiles", len(s), "on grid", int(use.sum()), flush=True)
    f, xy, s = f[use], xy[use], s[use]
    hyb = owl.hybrid_scores(ca, idx, s, size0)
    heat = owl.attention_map(mask.shape, ca, (1 if risk == "high" else -1) * hyb, b, scale)
    thumb, down = slide.thumbnail()
    fac = heat.shape[0] / thumb.shape[0]
    hs = heat[(np.arange(thumb.shape[0]) * fac).astype(int)][:, (np.arange(thumb.shape[1]) * fac).astype(int)]
    out = f"{R}/scratch/report_preview/{case}.pdf"; os.makedirs(os.path.dirname(out), exist_ok=True)
    owl.write_rich_report(out, slide, mask, scale, b, size0, xy, len(ca), s, f, years, risk, thumb, down, hs, proto, cfg.get("horizon_years", 10), 0,
                          info={"risk_years": cfg["risk_years"], "risk_grid": lin["risk_grid"], "years_grid": lin["years_grid"], "cv_c": 0.68})
    print(json.dumps({"case": case, "years": round(years, 2), "risk": risk, "pdf": out}), flush=True)
    slide.close()
