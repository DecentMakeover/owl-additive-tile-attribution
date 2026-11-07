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

Scripts resolve paths from `OWL_ROOT`, the directory holding `data/`, `models/`, `results/` and `algorithm/`. Run them from a copy of this repository with `export OWL_ROOT=$PWD`.

```
data/raw/images/<case>.tif
data/raw/tissue_masks/<case>_tissue.tif
data/raw/labels/training_labels.csv
```

Download UNI2-h into your Hugging Face cache at the pinned revision, and create an environment from `env/requirements-gpu.lock`.

## Reproducing the model

```bash
python scripts/extract_features.py --encoder uni2-h --grid 20x --read-level 0 --max-tiles 4000
python scripts/bg_filter_cv.py                     # background fractions and filter sensitivity
OWL_BG_T=0.95 python scripts/paper_analysis.py     # cross-validation, deletion test, prototypes
python scripts/train_final.py                      # models/linear_cox_uni2h_v2_bg095/
python scripts/build_prototypes.py                 # cluster centres and cohort references
```

Extraction resumes where it stopped, and it needs a GPU. Cross-validated features use a case-seeded random sample of 4000 tiles, filtered afterwards. The deployed pipeline filters first, then selects by position hash.

## Building the container

Grand Challenge runs x86, with an NVIDIA T4 in the challenge. `algorithm/model/` must contain `linear_cox.npz`, `owl_config.json`, `prototypes.npz` and `uni2-h/pytorch_model.bin`.

```bash
./scripts/build_container.sh     # build, test on one tile, save tarballs to upload/
python scripts/validate_native.py     # real slides on a local GPU (uses the Hugging Face cache)
```

`inference.py` supports both the Grand Challenge interface, `run(model)`, and the faithfulness notebook's, `get_args_parser()` and `run(args)`.

## Checks

| Script | What it does |
|---|---|
| `scripts/faith_eval.py` | The organisers' faithfulness logic on the real pipeline, with masks edited in memory |
| `scripts/asap_test/job.sh` | ASAP-written masks read back identically, and ASAP reads our maps |
| `scripts/edge_check.py` | Whether tile scores depend on distance from the tissue edge |
| `scripts/ink_check.py` | Whether surgical ink drives tile scores, using a colour rule |
| `scripts/test_hybrid_map.py` | Unit test of the hybrid map |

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

Tile scores are associations from one cohort, not causal effects. Map values outside the analysed tiles are estimates. Cluster descriptions need pathologist review. This is research code and is not for clinical use.

## Credits

`algorithm/app.py`, `do_build.sh`, `do_save.sh` and `do_test_run.sh` derive from the organisers' [example submission](https://github.com/KhrystynaFaryna/owl-challenge/tree/main/example-algorithm-submission). `faith_eval.py` follows their faithfulness notebook.

## Licence

Apache-2.0 for our code. See `LICENSE`. The encoder weights and challenge data have their own terms.
