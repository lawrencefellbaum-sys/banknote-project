# Banknote denomination recognition - ML term project scripts

## Setup (Colab or local)
    pip install -r requirements.txt        # Colab already has most of these
Edit `config.py`: point `DATASETS[...]["root"]` at the folder of each downloaded dataset
(zips inside are extracted automatically). Or set env vars KZ_DIR / BD_DIR / OUT_DIR.

## Run in order
| step | script | what it does | proposal item |
|---|---|---|---|
| 1 | `python 01_inspect_data.py` | finds images, infers labels from folder names, EDA plots, `manifest.csv` | EDA: class balance, image quality, conditions |
| 2 | `python 02_make_splits.py` | near-duplicate detection (dHash) + group-stratified 70/15/15 split | split plan / leakage check |
| 3 | `python 03_baselines.py` | majority + logistic regression (pixels, colour hist, HOG, all) | Baselines 1 & 2 |
| 4 | `python 04_frozen_mobilenet.py` | frozen ImageNet MobileNetV2 + linear head | Baseline 3 |
| 5 | `python 05_finetune_mobilenet.py --epochs 15` | fine-tune with rotation/brightness/blur/occlusion aug | Improved model (Update 3) |
| 6 | `python 06_error_analysis.py --preds <preds csv>` | accuracy by currency/side/fold/lighting/sharpness, confused pairs, costly (e.g. 5->50) errors | error analysis |
|   | `python compare_models.py` | one table of all models | |

Ablations: `05_... --no-aug --name mobilenet_noaug`, `--datasets bangla` / `--datasets kazakhstan`.

## Kazakhstan dataset specifics (YOLO + official Training/Validation)
- Labels come from the YOLO `.txt` files (class id of the largest box). Class names are read from
  `classes.txt` / `data.yaml` / `*.names` if the download has one; otherwise `config.py`
  `class_names` is used (assumes ids 0..13 = 1,2,5,...,20000 KZT). **Verify with
  `outputs/eda/samples_kazakhstan.png`** - each row is titled with the label it was given.
- Split: official Training = train (untouched). Official Validation is split ~50/50 into val and
  test (group-aware, stratified) -> ~70/15/15. The dataset has no official test set.
- Near-duplicates between official Training and Validation are dropped from val/test and listed in
  `outputs/dropped_leaks.csv` (use `--keep-leaks` to keep them). Mention this in the report.
- Boxes are stored in the manifest (`box_*`); cropping to the note is a possible later experiment.

## IMPORTANT: check step 1's label printout
Labels are inferred from folder names (`500_front` -> 500, `Tk 100` -> 100). If a dataset is
a flat folder labelled by file name, run `python 01_inspect_data.py --label-mode filename`.
Fix anything wrong before continuing. Side/folded flags only come from words in the path
(front/back/fold/crumpled); lighting/blur buckets are computed from the pixels.

## Report notes
- Test set is used once per model; choose models on validation.
- Class weights + label smoothing handle imbalance; no horizontal flips (mirrored notes never occur).
- Limitations to state: few currencies, no demographics, photos not taken by blind users.
