#!/usr/bin/env python3
"""Native GPU validation of the container code (algorithm/inference.py) with the final model .

For each case: stage /input-like dirs (symlinks), run inference.run(), record wall time, peak GPU memory, outputs;
compare the slide risk score with the same linear model applied to the stored training features.
Prints one JSON summary line; writes results/validate_native.json.
"""
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

R = __import__("os").environ.get("OWL_ROOT", ".")
MODEL = os.path.join(R, "scratch/model_linear_v2")  # assembled below: uni2-h weights + linear model
CASES = ["case_radboud_0000", "case_radboud_0001", "case_radboud_0002", "case_radboud_0651", "case_radboud_0403"]
sys.path.insert(0, os.path.join(R, "algorithm"))


def stage_model():
    os.makedirs(os.path.join(MODEL, "uni2-h"), exist_ok=True)
    w = os.path.join(MODEL, "uni2-h", "pytorch_model.bin")
    if not os.path.exists(w):
        os.symlink(os.path.realpath(os.path.expanduser(
            "~/.cache/huggingface/hub/models--MahmoodLab--UNI2-h/snapshots/d517a8dd47902dd7c308b3c36f63bce47e7b9a43/pytorch_model.bin")), w)
    for f in ("linear_cox.npz", "owl_config.json", "prototypes.npz"):
        shutil.copy2(os.path.join(R, "models/linear_cox_uni2h_v2_bg095", f), os.path.join(MODEL, f))


def stage_case(case, base):
    shutil.rmtree(base, ignore_errors=True)
    for sub, src in (("prostatectomy-wsi", f"data/raw/images/{case}.tif"),
                     ("prostatectomy-tissue-mask", f"data/raw/tissue_masks/{case}_tissue.tif")):
        d = os.path.join(base, "input/images", sub)
        os.makedirs(d)
        os.symlink(os.path.join(R, src), os.path.join(d, os.path.basename(src)))
    shutil.copy2(os.path.join(R, "external/owl-challenge/example-algorithm-submission/test/input/interf0/inputs.json"),
                 os.path.join(base, "input/inputs.json"))


def main():
    stage_model()
    os.environ["OWL_MODEL_DIR"] = MODEL
    import inference
    import owl_pipeline as owl

    t0 = time.time()
    model = inference.init_model()
    load_s = time.time() - t0
    lin = np.load(os.path.join(MODEL, "linear_cox.npz"))
    rows = []
    for case in CASES:
        base = os.path.join(R, "scratch/validate", case)
        stage_case(case, base)
        inference.INPUT_PATH = owl.Path(base) / "input"
        inference.OUTPUT_PATH = owl.Path(base) / "output"
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        inference.run(model)
        secs = time.time() - t
        out = inference.OUTPUT_PATH
        years = json.loads((out / "overall-survival-years.json").read_text())
        risk_cls = json.loads((out / "prostate-cancer-risk-classification.json").read_text())
        heat = out / "images/prostatectomy-overall-survival-attribution-heatmap/output.tif"
        import tifffile
        h = tifffile.imread(heat, key=0)
        mk = owl.read_mask(os.path.join(R, f"data/raw/tissue_masks/{case}_tissue.tif"))[0]
        assert h.shape == mk.shape and h.dtype == np.uint8 and h.max() == 255, (h.shape, mk.shape, h.dtype, int(h.max()))
        import re
        pages = len(re.findall(rb"/Type\s*/Page\b", (out / "pathology-report.pdf").read_bytes()))
        assert pages == 4, f"expected the 4-page report, got {pages} pages"
        stored = np.load(os.path.join(R, "data/derived/features/uni2-h_20x_L0_k4000", f"{case}.npz"))["feats"].astype(np.float32)
        bgk = np.load(os.path.join(R, "data/derived/tile_bg", f"{case}.npy")).astype(np.float32) <= 0.95
        stored = stored[bgk] if bgk.any() else stored
        stored_risk = float((stored @ lin["w"] + lin["b"]).mean())
        stored_years = float(np.interp(stored_risk, lin["risk_grid"], lin["years_grid"]))
        rows.append({"case": case, "secs": round(secs, 1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                     "years": years, "risk": risk_cls, "years_from_training_features": round(stored_years, 3),
                     "heatmap_ok": heat.exists() and heat.stat().st_size > 0,
                     "pdf_ok": (out / "pathology-report.pdf").read_bytes()[:5] == b"%PDF-"})
        print(json.dumps(rows[-1]), flush=True)
    ok = all(r["heatmap_ok"] and r["pdf_ok"] for r in rows)
    summary = {"result": "validate_native", "ok": ok, "model_load_s": round(load_s, 1),
               "max_case_s": max(r["secs"] for r in rows), "max_peak_gpu_gb": max(r["peak_gpu_gb"] for r in rows),
               "max_abs_years_diff": round(max(abs(r["years"] - r["years_from_training_features"]) for r in rows), 3)}
    json.dump({**summary, "cases": rows}, open(os.path.join(R, "results/validate_native.json"), "w"), indent=2)
    print(json.dumps(summary))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
