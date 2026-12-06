"""Central settings. Edit the paths below, nothing else is required.

Point each entry at the folder where you unzipped/downloaded that dataset
(Google Drive path if you use Colab, e.g. /content/drive/MyDrive/data/kazakhstan).
Zip files found inside these folders are extracted automatically.
"""
import os

DATASETS = {
    # name: {"root": folder, "currency": code}
    # Kazakhstan (Mendeley): YOLO annotations, official Training/Validation folders (70:30).
    # Class names are read from classes.txt / data.yaml / *.names if present, otherwise from
    # "class_names" below (index = YOLO class id). VERIFY the id -> denomination mapping
    # against the sample grid that 01_inspect_data.py produces.
    "kazakhstan": {"root": os.environ.get("KZ_DIR", "Dataset Of Kazakhstan Banknotes with Annotations"), "currency": "KZT",
                   "format": "yolo",
                   "class_names": ["1", "2", "5", "10", "20", "50", "100", "200", "500",
                                   "1000", "2000", "5000", "10000", "20000"]},
    # Bangla (Kaggle): class = folder name
    "bangla":     {"root": os.environ.get("BD_DIR", "bangla_currency"),     "currency": "BDT",
                   "format": "folder"},
}

OUT_DIR = os.environ.get("OUT_DIR", "outputs")   # manifests, splits, features, plots, metrics
SEED = 42
SPLIT = (0.70, 0.15, 0.15)       # train / val / test (approximate, group-aware)
DUP_HAMMING_THRESHOLD = 4         # dHash bits (of 64) at or below which two images count as near-duplicates

# Baseline image sizes
PIXEL_SIZE = 32                   # downsampled pixels for logistic regression
HOG_SIZE = 128
