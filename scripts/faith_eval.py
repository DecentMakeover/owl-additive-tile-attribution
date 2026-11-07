#!/usr/bin/env python3
"""Organisers' faithfulness metric on the real pipeline (resumable, GPU).

Copies the patch, ranking and scoring logic of faithfulness_blackbox.ipynb (KhrystynaFaryna/owl-challenge) and runs the
container's own functions on each edited mask in memory (no ASAP on arm64). Tile scores are cached per coordinate, so
repeated runs only encode new tiles; the cache gives the same score the pipeline would, because tile scores are deterministic.

Map variants, all scored against the same random removals:
  sparse   v2 map, analysed tiles only          hybrid32 v3 map (exact + 32-NN estimate)
  hybrid8, hybrid128  other neighbour counts    flip32   hybrid32 with the order reversed (255 = most protective)
pred_top / pred_bottom estimate each direction's AUC from the hybrid scores alone (no labels, no extra runs), so a per-slide
choice of direction can be evaluated afterwards. Before the first case, inference.run(args) is called the way the notebook
calls it, with no inputs.json. Appends one JSON line per case to results/faith_eval.jsonl.
"""
import hashlib
import json
import math
import os
import shutil
import sys
import time

import numpy as np

R = __import__("os").environ.get("OWL_ROOT", ".")
sys.path.insert(0, os.path.join(R, "algorithm"))
MODEL = os.path.join(R, "scratch/model_linear_v2")
os.environ["OWL_MODEL_DIR"] = MODEL
OUT = os.path.join(R, "results/faith_eval.jsonl")
N_CASES = int(os.environ.get("FAITH_CASES", 24))
BUDGET = float(os.environ.get("FAITH_BUDGET", 3300))
STEPS = [1, 2, 4, 8, 16, 32, 64]
SEEDS = (33, 79)
TIE_SEED, PATCH_SIZE, SPACING, PATCH_TISSUE_MIN = 0, 256, 0.5, 0.10


# ---- copied from the organisers' notebook
def find_tissue_patches(tissue, tile, min_fraction):
    h, w = tissue.shape
    counts = np.add.reduceat(np.add.reduceat(tissue.astype(np.int64), np.arange(0, h, tile), axis=0), np.arange(0, w, tile), axis=1)
    rows, cols = np.nonzero((counts > 0) & (counts >= min_fraction * tile ** 2))
    return rows, cols, counts[rows, cols]


def patch_medians(values, tissue, rows, cols, tile):
    medians = np.empty(len(rows), dtype=np.float64)
    for i, (r, c) in enumerate(zip(rows, cols)):
        window = (slice(r * tile, (r + 1) * tile), slice(c * tile, (c + 1) * tile))
        medians[i] = np.median(values[window][tissue[window]])
    return medians


def patches_to_remove(pct, n):
    return math.ceil(round(pct * n / 100, 6))


def attribution_order(medians, tie_seed):
    shuffled = np.random.default_rng(tie_seed).permutation(len(medians))
    return shuffled[np.argsort(-medians[shuffled], kind="stable")]


def remove_patches(mask, rows, cols, tile):
    out = mask.copy()
    for r, c in zip(rows, cols):
        out[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = 0
    return out


def curve_auc(values):
    x = np.r_[0.0, np.asarray(STEPS, dtype=np.float64) / 100]
    y = np.r_[0.0, np.asarray(values, dtype=np.float64)]
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2) / (x[-1] - x[0]))


def curve_auc_equal(values):
    y = np.r_[0.0, np.asarray(values, dtype=np.float64)]
    return float(np.sum((y[1:] + y[:-1]) / 2) / (len(y) - 1))


def mask_tile_size(slide, mask_shape):
    shapes = [(s[1], s[0]) for s in slide.level_shapes]
    downs = [shapes[0][0] / s[0] for s in shapes]
    spacings = [slide.mpp * d for d in downs]
    level = int(np.argmin([abs(d - SPACING / spacings[0]) for d in downs]))
    factor = int(round(SPACING / spacings[level]))
    tile = PATCH_SIZE * factor * downs[level] * mask_shape[1] / shapes[0][0]
    return int(round(tile)), round(float(tile), 3)


# ---- end of copied logic
def dataset_stats(lin):
    """Mean and SD of the final model's unperturbed years on all stored training slides (the notebook's z statistics)."""
    fp = os.path.join(R, "results/faith_eval_zstats.json")
    if os.path.exists(fp):
        return json.load(open(fp))
    F, B = os.path.join(R, "data/derived/features/uni2-h_20x_L0_k4000"), os.path.join(R, "data/derived/tile_bg")
    ys = []
    for f in sorted(os.listdir(F)):
        c = f[:-4]
        fe = np.load(os.path.join(F, f))["feats"].astype(np.float32)
        k = np.load(os.path.join(B, f"{c}.npy")).astype(np.float32) <= 0.95
        fe = fe[k] if k.any() else fe
        ys.append(float(np.interp(float((fe @ lin["w"] + lin["b"]).mean()), lin["risk_grid"], lin["years_grid"])))
    s = {"mean": float(np.mean(ys)), "sd": float(np.std(ys, ddof=1)), "n": len(ys)}
    json.dump(s, open(fp, "w"))
    return s


def notebook_style_check(inference, owl, case):
    """get_args_parser + run(args), no inputs.json, mask named <stem>_tissue.tif, as the notebook links them."""
    base = os.path.join(R, "scratch/faith_nb_check")
    shutil.rmtree(base, ignore_errors=True)
    for sub, src in (("prostatectomy-wsi", f"data/raw/images/{case}.tif"), ("prostatectomy-tissue-mask", f"data/raw/tissue_masks/{case}_tissue.tif")):
        d = os.path.join(base, "input/images", sub); os.makedirs(d)
        os.symlink(os.path.join(R, src), os.path.join(d, os.path.basename(src)))
    args = inference.get_args_parser().parse_args(["--input", f"{base}/input", "--output", f"{base}/output", "--model-dir", MODEL])
    inference.run(args)
    years = float(json.loads(open(f"{base}/output/overall-survival-years.json").read()))
    heat = f"{base}/output/images/prostatectomy-overall-survival-attribution-heatmap/output.tif"
    assert os.path.getsize(heat) > 0 and open(f"{base}/output/pathology-report.pdf", "rb").read(5) == b"%PDF-"
    return years, heat


def main():
    t_start = time.time()
    import inference
    import owl_pipeline as owl
    lab = sorted(f[:-4] for f in os.listdir(os.path.join(R, "data/derived/features/uni2-h_20x_L0_k4000")))
    cases = sorted(lab, key=lambda c: hashlib.sha256(c.encode()).hexdigest())[:N_CASES]
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["case"] for l in open(OUT)}
    lin = np.load(os.path.join(MODEL, "linear_cox.npz"))
    z = dataset_stats(lin)
    print(json.dumps({"z_stats": z, "cases": len(cases), "done": len(done)}), flush=True)
    model = owl.Model(MODEL)
    inference._MODEL = model
    bg_max, K = float(model.cfg["max_background"]), int(model.cfg["max_tiles"])
    check_needed = not done

    for case in cases:
        if case in done:
            continue
        if time.time() - t_start > BUDGET:
            print(json.dumps({"result": "faith_eval_slot_end", "done": len(done)}), flush=True)
            return
        t0 = time.time()
        slide = owl.Slide(os.path.join(R, f"data/raw/images/{case}.tif"))
        mask, mask_mpp, _ = owl.read_mask(os.path.join(R, f"data/raw/tissue_masks/{case}_tissue.tif"))
        scale = mask_mpp / slide.mpp
        cfull, size0, b = owl.tile_grid(mask, mask_mpp, slide, model.cfg["tile_um"])
        frac = owl.background_fraction(slide, cfull, size0)
        keep_bg = {(int(x), int(y)) for (x, y), f in zip(cfull, frac) if f <= bg_max}
        anybg = bool(keep_bg)
        cache = {}

        def scores_for(coords):
            miss = np.array([c for c in map(tuple, coords.tolist()) if c not in cache], dtype=np.int64).reshape(-1, 2)
            if len(miss):
                sc = (model.features(slide, miss, size0).float() @ model.w + model.b).cpu().numpy()
                for c, s in zip(map(tuple, miss.tolist()), sc):
                    cache[c] = float(s)
            return np.array([cache[c] for c in map(tuple, coords.tolist())], dtype=np.float32)

        def pipeline(m):
            """The container's route from a mask to a prediction."""
            ca, _, _ = owl.tile_grid(m, mask_mpp, slide, model.cfg["tile_um"])
            if anybg and len(ca):
                kept = np.array([tuple(c) in keep_bg for c in ca.tolist()], bool)
                if kept.any():
                    ca = ca[kept]
            idx = owl.select_tiles(ca, K)
            co = ca[idx]
            if len(co) == 0:
                return float(np.mean(model.cfg["risk_years"])), 0
            risk = float(scores_for(co).mean())
            return float(np.interp(risk, model.risk_grid, model.years_grid)), len(co)

        ca0, _, _ = owl.tile_grid(mask, mask_mpp, slide, model.cfg["tile_um"])
        kept = np.array([tuple(c) in keep_bg for c in ca0.tolist()], bool)
        ca0 = ca0[kept] if kept.any() else ca0
        idx0 = owl.select_tiles(ca0, K)
        s0 = scores_for(ca0[idx0])
        risk0 = float(s0.mean())
        base_years = float(np.interp(risk0, model.risk_grid, model.years_grid))
        if check_needed:  # one real call through the notebook's interface
            nb_years, heat_fp = notebook_style_check(inference, owl, case)
            d = abs(nb_years - base_years) / z["sd"]
            print(json.dumps({"notebook_style_call": case, "years": nb_years, "harness_years": base_years, "abs_delta_z": d}), flush=True)
            assert d <= 0.01, "harness does not reproduce inference.run"
            check_needed = False

        hyb = {k: owl.hybrid_scores(ca0, idx0, s0, size0, k=k) for k in (8, 32, 128)}
        maps = {"sparse": owl.attention_map(mask.shape, ca0[idx0], s0, b, scale)}
        for k, h in hyb.items():
            maps[f"hybrid{k}"] = owl.attention_map(mask.shape, ca0, h, b, scale)
        maps["flip32"] = np.where(maps["hybrid32"] > 0, 256 - maps["hybrid32"].astype(np.int16), 0).astype(np.uint8)

        tile, tile_raw = mask_tile_size(slide, mask.shape)
        tissue = mask == 1
        rows, cols, _ = find_tissue_patches(tissue, tile, PATCH_TISSUE_MIN)
        n = len(rows)
        orders = {name: attribution_order(patch_medians(mp, tissue, rows, cols, tile), TIE_SEED) for name, mp in maps.items()}
        for seed in SEEDS:
            orders[f"seed{seed}"] = np.random.default_rng(seed).permutation(n)

        to_z = lambda y: (y - z["mean"]) / z["sd"]  # noqa: E731
        curves, years_at, n_used = {}, {}, {}
        for name, order in orders.items():
            ys = []
            for pct in STEPS:
                sel = order[:patches_to_remove(pct, n)]
                y, used = pipeline(remove_patches(mask, rows[sel], cols[sel], tile))
                ys.append(y); n_used[f"{name}_{pct}"] = used
            years_at[name] = ys
            curves[name] = [abs(to_z(y) - to_z(base_years)) for y in ys]
        rand = np.mean([curves[f"seed{s}"] for s in SEEDS], axis=0)
        row = {"case": case, "base_years": base_years, "risk0": risk0, "tile_mask_px": tile, "tile_raw": tile_raw, "n_patches": n,
               "n_grid": int(len(ca0)), "n_analysed": int(len(idx0)), "n_encoded": len(cache), "curves": curves, "years": years_at,
               "auc_random": curve_auc(rand), "secs": round(time.time() - t0, 1)}
        for name in maps:
            row[f"gap_{name}"] = curve_auc(curves[name]) - row["auc_random"]
            row[f"gap_equal_{name}"] = curve_auc_equal(curves[name]) - curve_auc_equal(rand)
        # direction estimate from the hybrid scores alone
        hs = np.sort(hyb[32])
        est = {}
        for lab_, rem in (("pred_top", lambda f: hs[:-f]), ("pred_bottom", lambda f: hs[f:])):
            v = [abs(to_z(float(np.interp(float(rem(max(1, int(round(p / 100 * len(hs))))).mean()), model.risk_grid, model.years_grid))) - to_z(base_years)) for p in STEPS]
            est[lab_] = curve_auc(v)
        row.update(est)
        slide.close()
        with open(OUT, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        done.add(case)
        print(json.dumps({k: (round(row[k], 4) if isinstance(row[k], float) else row[k]) for k in row if k not in ("curves", "years")}), flush=True)
    rows = [json.loads(l) for l in open(OUT)]
    print(json.dumps({"result": "faith_eval_done", "n": len(rows), **{f"mean_gap_{m}": round(float(np.mean([r[f"gap_{m}"] for r in rows])), 4) for m in ("sparse", "hybrid8", "hybrid32", "hybrid128", "flip32")}}), flush=True)


if __name__ == "__main__":
    main()
