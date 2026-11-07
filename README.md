# Additive tile attribution for biochemical recurrence

Code for an entry to the [OWL challenge](https://owl.grand-challenge.org) (CVPath at WACV 2027): predict time to biochemical recurrence (BCR) from prostatectomy whole-slide images, with an attribution map and a per-case report.

A frozen pathology foundation model embeds tissue tiles, and a penalised linear Cox model acts on the mean embedding. The slide's log-risk is therefore the mean of per-tile scores, so each analysed tile's contribution is exact, and the score also splits exactly across tissue clusters.

Models use images and outcomes only: no grading systems and no pattern annotations.

## What is not in this repository

- **Pathology data.** Get the slides, masks and labels from the challenge.
- **Encoder weights.** UNI2-h is gated. Request access at <https://huggingface.co/MahmoodLab/UNI2-h> with your own account and accept its terms. We pin revision `d517a8dd47902dd7c308b3c36f63bce47e7b9a43`.
- **Trained model files.** `linear_cox.npz` and `prototypes.npz` are produced by the steps below.

## Layout

| Path | Contents |
|---|---|
| `algorithm/` | The container: `inference.py`, `owl_pipeline.py`, the server and build scripts |
| `scripts/` | Features, cross-validation, final training, faithfulness and artefact checks |
| `scripts/asap_test/` | x86 check that ASAP-written masks and our maps read back identically |
| `env/requirements-gpu.lock` | Pinned training environment |

## Setup

Clone this repository and work inside it, with `export OWL_ROOT=$PWD`. Data and outputs must live under this folder, because some scripts resolve paths from their own location. Scripts that check free memory need Linux.

```
data/raw/images/<case>.tif
data/raw/tissue_masks/<case>_tissue.tif
data/raw/labels/training_labels.csv
```

Create an environment from `env/requirements-gpu.lock`; its header gives the install command and the platform it was frozen on. Download UNI2-h into your Hugging Face cache at the pinned revision, using your own access. The scripts expect the default cache location, `~/.cache/huggingface`.

## Reproducing the model

Run these in order. Extraction needs a GPU, and it resumes where it stopped.

```bash
python scripts/make_tiles.py
python scripts/extract_features.py --encoder uni2-h --grid 20x --read-level 0 --max-tiles 4000 --time-budget 100000
OWL_BG_T=1.0 python scripts/bg_filter_cv.py        # writes data/derived/tile_bg, compares thresholds
OWL_BG_T=0.95 python scripts/paper_analysis.py     # cross-validation, deletion test, prototypes
python scripts/train_final.py                      # models/linear_cox_uni2h_v2_bg095/
python scripts/build_prototypes.py                 # cluster centres and cohort references
```

Cross-validated features use a case-seeded random sample of 4000 tiles, filtered afterwards. The deployed pipeline filters first, then selects by position hash. `train_final.py` stores cross-validated values from our run in the config; replace them with yours.

Optional analyses: `tune_models.py` and `tune_linear_nested.py` (tuning and nested selection), `train_mil.py` (attention baseline), `fusion_cv.py` (encoder fusion, which also needs Virchow2 features and your own access to its weights).

## Building the container

Grand Challenge runs x86, with an NVIDIA T4 in the challenge. Before building:

- `algorithm/model/` must contain `uni2-h/pytorch_model.bin` as a real file, not a symlink. Test inputs must be real files too. The script copies in the trained files.
- `algorithm/test/input/interf0/images/prostatectomy-wsi/` and `.../prostatectomy-tissue-mask/` must each contain one training slide and its mask.

```bash
./scripts/build_container.sh          # build, test on one tile, save tarballs to upload/
python scripts/validate_native.py     # real slides on a local GPU, from the Hugging Face cache
```

`inference.py` supports both the Grand Challenge interface, `run(model)`, and the faithfulness notebook's, `get_args_parser()` and `run(args)`.

## Checks

Run `validate_native.py` first, because it assembles `scratch/model_linear_v2` and the outputs these use.

```bash
FAITH_CASES=48 FAITH_BUDGET=100000 python scripts/faith_eval.py   # the organisers' faithfulness logic, masks edited in memory
python scripts/faith_summary.py               # Table 2 values, and years compared with log-risk
python scripts/edge_check.py 150              # do tile scores depend on distance from the tissue edge?
python scripts/ink_check.py 60                # does surgical ink matter? (colour rule)
python scripts/artefact_followup.py           # edge drop test, montage of ink-flagged tiles
OWL_ROOT=$PWD bash scripts/asap_test/job.sh   # ASAP-written masks read back identically, x86 emulated if needed
python scripts/test_hybrid_map.py             # unit test of the hybrid map
```

## Results on the 508 training cases (87 events)

| Result | Value |
|---|---|
| Cross-validated C-index, 64 components | 0.684 (fold s.d. 0.047) |
| Nested cross-validation | 0.675 |
| Deployed ensemble (not nested) | 0.700 |
| Faithfulness gap, analysed tiles only (48 slides) | 0.02 |
| Faithfulness gap, hybrid map, risk-raising brightest | 0.58 |
| Faithfulness gap, deployed map | 1.39 |

These are our own runs on training slides, not the organisers' evaluation. The rise from 0.58 to 1.39 comes entirely from predicted years saturating near the 10-year horizon: on log-risk, the two directions score the same. Grouping medium with low in the deployed map was a choice made knowing the metric; grouping medium with high scores 0.83.

## Limits

- Tile scores are associations from one cohort, not causal effects. Cluster descriptions need pathologist review.
- Only analysed tiles are exact; other map values are estimates.
- The faithfulness numbers come from 48 training slides that the final model was trained on, with masks edited in memory. The direction was compared after seeing the first 24 slides.
- The background threshold was set after inspecting prototypes and cross-validation. Tighter filters lower the C-index, and background may still contribute.
- Tiles at the tissue edge score 0.19 within-slide s.d. higher. Dropping them moves slide scores by 0.12 against a spread of 1.76, though 9 of 150 slides near a threshold change risk group.
- Tiles flagged for surgical ink by a colour rule score 0.23 s.d. higher. Dropping them moves slide scores by 0.04 against a spread of 1.63. A spot check of 36 flagged tiles showed mostly ink. The model was not refit in either test.
- The ASAP compatibility test covered one slide under emulation.
- This is research code and is not for clinical use.

## Credits

`algorithm/app.py`, `Dockerfile`, `do_build.sh`, `do_save.sh`, `do_test_run.sh` and `test/input/interf0/inputs.json` derive from the organisers' [example submission](https://github.com/KhrystynaFaryna/owl-challenge/tree/main/example-algorithm-submission). The patch, ranking and scoring functions in `scripts/faith_eval.py` are copied from their faithfulness notebook. See `NOTICE`.

## Licence

Apache-2.0 for our code. See `LICENSE`. The files listed in `NOTICE` come from the organisers and are not covered by that grant. The encoder weights and challenge data have their own terms.
