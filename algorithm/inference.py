"""OWL algorithm for Grand Challenge (invoke API; see app.py from the organizer template).

  init_model() - load UNI2-h + ABMIL from /opt/ml/model once at server start.
  run(model)   - per case: read /input, write the four outputs to /output.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import owl_pipeline as owl

INPUT_PATH = Path(os.environ.get("OWL_INPUT", "/input"))
OUTPUT_PATH = Path(os.environ.get("OWL_OUTPUT", "/output"))
MODEL_DIR = Path(os.environ.get("OWL_MODEL_DIR", "/opt/ml/model"))


_MODEL = None


def init_model():
    return owl.Model(MODEL_DIR)


def get_args_parser():
    """For the organisers' faithfulness notebook, which calls run(args) with the parsed arguments."""
    parser = argparse.ArgumentParser("OWL inference", add_help=False)
    parser.add_argument("--input", default=str(INPUT_PATH))
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    return parser


def run(model=None):
    """run(model) from the Grand Challenge server, or run(args) / run() from the faithfulness notebook."""
    global INPUT_PATH, OUTPUT_PATH, MODEL_DIR, _MODEL
    if isinstance(model, argparse.Namespace):
        INPUT_PATH, OUTPUT_PATH, MODEL_DIR = Path(model.input), Path(model.output), Path(model.model_dir)
        model = None
    if model is None:
        if _MODEL is None:
            _MODEL = init_model()
        model = _MODEL
    try:
        return _run(model)
    except Exception:
        traceback.print_exc(file=sys.stdout)  # visible in the job log before the server answers 500
        sys.stdout.flush()
        raise


def _run(model):
    t0 = time.time()
    inputs_fp = INPUT_PATH / "inputs.json"  # absent when run by the faithfulness notebook: default paths apply
    inputs = json.loads(inputs_fp.read_text()) if inputs_fp.exists() else []
    slugs = {sv["socket"]["slug"]: sv["socket"]["relative_path"] for sv in inputs}
    wsi_path = owl.find_image(INPUT_PATH / slugs.get("prostatectomy-tissue-whole-slide-image", "images/prostatectomy-wsi"))
    mask_path = owl.find_image(INPUT_PATH / slugs.get("prostatectomy-tissue-mask", "images/prostatectomy-tissue-mask"))
    owl.log(f"wsi={wsi_path} mask={mask_path}")

    slide = owl.Slide(wsi_path)
    mask, mask_mpp, mask_page = owl.read_mask(mask_path)
    if not mask_mpp:
        mask_mpp = slide.mpp * slide.shape[0] / mask.shape[0]
    scale = mask_mpp / slide.mpp
    coords_all, size0, b = owl.tile_grid(mask, mask_mpp, slide, model.cfg["tile_um"])
    bg_max = float(model.cfg.get("max_background", 1.0))
    if bg_max < 1.0 and len(coords_all):
        frac = owl.background_fraction(slide, coords_all, size0)
        if (frac <= bg_max).any():
            owl.log(f"background filter: dropping {(frac > bg_max).sum()} of {len(coords_all)} tiles (> {bg_max})")
            coords_all = coords_all[frac <= bg_max]
    max_tiles = int(os.environ.get("OWL_MAX_TILES", model.cfg["max_tiles"]))
    idx = owl.select_tiles(coords_all, max_tiles)
    coords = coords_all[idx]
    owl.log(f"slide {slide.shape} mpp={slide.mpp:.4f} mask {mask.shape} mpp={mask_mpp:.3f} grid={len(coords_all)} using={len(coords)}")

    if len(coords):
        feats = model.features(slide, coords, size0)
        years, risk, att, extra = model.predict(feats)
    else:  # no tissue found: fall back to the cohort median prediction
        years, risk, att, extra = float(np.mean(model.cfg["risk_years"])), "medium", np.zeros(0), {"risk_score": 0.0}
    owl.log(f"years={years:.3f} risk={risk} ({time.time() - t0:.0f}s)")

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    (OUTPUT_PATH / "overall-survival-years.json").write_text(json.dumps(round(years, 4)))
    (OUTPUT_PATH / "prostate-cancer-risk-classification.json").write_text(json.dumps(risk))

    if model.kind == "linear_cox" and len(att):  # hybrid map: all tissue tiles, so a mask-edit test can remove regions
        t_map = time.time()
        # Brighter = evidence for this slide's risk group: risk-raising tissue if high, otherwise risk-lowering tissue.
        evidence_sign = 1.0 if risk == "high" else -1.0
        heat = owl.attention_map(mask.shape, coords_all, evidence_sign * owl.hybrid_scores(coords_all, idx, att, size0), b, scale)
        owl.log(f"hybrid map over {len(coords_all)} tiles from {len(coords)} analysed, risk={risk}, "
                f"brightest={'risk-raising' if evidence_sign > 0 else 'risk-lowering'} ({time.time() - t_map:.1f}s)")
    else:
        heat = owl.attention_map(mask.shape, coords, att, b, scale)
    owl.write_pyramid_tiff(str(OUTPUT_PATH / "images/prostatectomy-overall-survival-attribution-heatmap/output.tif"),
                           heat, mask_mpp, mask_page)

    thumb, down = slide.thumbnail()
    f = heat.shape[0] / thumb.shape[0]
    heat_small = heat[(np.arange(thumb.shape[0]) * f).astype(int)][:, (np.arange(thumb.shape[1]) * f).astype(int)]
    n_top = 4 if model.kind == "linear_cox" else 8
    top = np.argsort(-att)[:n_top] if len(att) else []
    top_tiles = [slide.read(int(coords[i][0]), int(coords[i][1]), size0) for i in top]
    low = np.argsort(att)[:4] if len(att) and model.kind == "linear_cox" else []
    low_tiles = [slide.read(int(coords[i][0]), int(coords[i][1]), size0) for i in low]
    map_title = "Tile attribution (brighter = higher attention)"
    if model.kind == "linear_cox":
        map_title = ("Evidence for this risk group: brighter = pushes towards earlier recurrence" if risk == "high"
                     else "Evidence for this risk group: brighter = pushes towards later recurrence")
        notes = [
            "Method: UNI2-h tile features (permitted encoder), averaged over the analysed tiles, then a penalised linear",
            "Cox model trained on patient outcomes only (no grading systems, no pattern annotations).",
            "Because the model is linear in the averaged features, the slide risk score equals the mean of the per-tile",
            "scores. Heatmap, rank-scaled 1-255 (0 = background): brighter = evidence for this slide's risk group, so",
            "risk-raising tissue if HIGH, risk-lowering tissue if MEDIUM or LOW. Analysed tiles are exact; other tissue",
            "tiles are estimated from the 32 nearest analysed tiles. Associations in one cohort, not causal effects.",
            "Years = restricted mean recurrence-free time over "
            f"{model.cfg.get('horizon_years', 10):.0f} years.",
            f"Slide risk score {extra['risk_score']:+.3f}. Runtime {time.time() - t0:.0f}s.",
        ]
    else:
        notes = [
            "Method: UNI2-h tile features (permitted encoder) -> gated attention MIL trained on patient outcomes only",
            "(no grading systems, no pattern annotations). Attention ranks tiles by their weight in the slide embedding;",
            "the heatmap shows the analysed tiles, rank-scaled 1-255 (0 = not analysed / background).",
            f"Runtime {time.time() - t0:.0f}s.",
        ]
    report_fp = str(OUTPUT_PATH / "pathology-report.pdf")
    rich_ok = False
    if model.kind == "linear_cox" and len(att) and getattr(model, "proto", None) is not None:
        try:
            owl.write_rich_report(report_fp, slide, mask, scale, b, size0, coords, len(coords_all), att,
                                  feats.float().cpu().numpy(), years, risk, thumb, down, heat_small, model.proto,
                                  model.cfg.get("horizon_years", 10), time.time() - t0,
                                  info={"risk_years": model.cfg["risk_years"], "risk_grid": model.risk_grid,
                                        "years_grid": model.years_grid, "cv_c": 0.68})  # nested CV 0.675, k64 0.684
            rich_ok = True
        except Exception:  # the report must never cost a case: fall back to the simple page
            traceback.print_exc(file=sys.stdout)
    if not rich_ok:
        owl.write_report(report_fp, years, risk, thumb, heat_small, top_tiles,
                         len(coords), len(coords_all), notes, low_tiles=low_tiles, map_title=map_title)
    slide.close()
    owl.log(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(run(get_args_parser().parse_args()))
