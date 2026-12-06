"""Shared helpers: file discovery, label inference, image loading, metrics, plots."""
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, recall_score)

try:
    from tqdm import tqdm
except ImportError:                      # progress bars are optional
    def tqdm(it, **kw): return it

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
GENERIC_DIRS = {"train", "test", "val", "valid", "validation", "training", "images", "image",
                "img", "imgs", "data", "dataset", "datasets", "all", "raw", "_extracted",
                "jpg", "jpeg", "png", "photos", "pictures"}
SIDE_WORDS = {"front": "front", "obverse": "front", "back": "back", "reverse": "back", "rear": "back"}
FOLD_WORDS = ("fold", "crumpl", "crease", "wrinkl")


# ----------------------------------------------------------------- discovery
def extract_zips(root):
    """Extract any .zip under root into <root>/_extracted/<zipname>/ (once, nested zips too)."""
    root = Path(root)
    for _ in range(3):
        did = False
        for z in list(root.rglob("*.zip")):
            dest = root / "_extracted" / z.stem
            if dest.exists():
                continue
            print(f"  extracting {z.name} (one-off, may take a minute) ...")
            dest.mkdir(parents=True)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(dest)  # zipfile strips absolute paths / '..' components
            did = True
        if not did:
            break


def find_images(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root.resolve()}  (edit config.py)")
    extract_zips(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())


# ----------------------------------------------------------------- labels
def _clean(s):
    return re.sub(r"[\s_\-]+", " ", s.strip().lower())


def infer_raw_label(path, root, mode="folder"):
    """Return the raw class name for an image.

    mode='folder'  : deepest parent folder that is not a generic name (train/test/images...)
    mode='filename': file name with trailing counters stripped ('100_17.jpg' -> '100')
    """
    rel = Path(path).relative_to(root)
    if mode == "filename":
        return re.sub(r"[\s_\-]*\(?\d+\)?$", "", rel.stem) or rel.stem
    for part in reversed(rel.parts[:-1]):
        if _clean(part) not in GENERIC_DIRS:
            return part
    # flat layout: fall back to the filename
    return re.sub(r"[\s_\-]*\(?\d+\)?$", "", rel.stem) or rel.stem


def normalize_denom(raw):
    """'500_front' / '500 Tenge' / '500tk' -> '500'.  Non-numeric names are kept cleaned."""
    s = _clean(raw)
    for w in SIDE_WORDS:
        s = s.replace(w, " ")
    m = re.search(r"\d[\d,]*", s)
    if m:
        return str(int(m.group().replace(",", "")))
    return s.strip().replace(" ", "_") or "unknown"


def path_flags(path):
    low = str(path).lower()
    side = next((v for k, v in SIDE_WORDS.items() if k in low), "unknown")
    folded = any(w in low for w in FOLD_WORDS)
    return side, folded


# ----------------------------------------------------------------- images
def load_rgb(path, size=None):
    im = Image.open(path)
    im = ImageOps.exif_transpose(im).convert("RGB")
    if size is not None:
        im = im.resize((size, size) if isinstance(size, int) else size, Image.BILINEAR)
    return im


def dhash(path, hash_size=8):
    """Difference hash -> flat bool array of hash_size*hash_size bits."""
    im = load_rgb(path).convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


# ----------------------------------------------------------------- metrics
def sort_labels(labels):
    """Sort 'KZT_500' style labels by currency then numeric denomination."""
    def key(l):
        cur, _, d = l.rpartition("_")
        return (cur, int(d) if d.isdigit() else 10**9, l)
    return sorted(labels, key=key)


def evaluate(y_true, y_pred, labels, name, out_dir, split):
    """Print + save metrics, per-class recall, confusion matrix. Returns summary dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    pd.DataFrame({"label": labels, "recall": rec,
                  "support": [int(np.sum(np.asarray(y_true) == l)) for l in labels]}
                 ).to_csv(out_dir / f"per_class_recall_{name}_{split}.csv", index=False)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / f"confusion_{name}_{split}.csv")
    plot_confusion(cm, labels, f"{name} ({split})  acc={acc:.3f}  macro-F1={mf1:.3f}",
                   out_dir / f"confusion_{name}_{split}.png")
    print(f"[{name:<22}] {split:<5} acc={acc:.4f}  macro-F1={mf1:.4f}")
    return {"model": name, "split": split, "accuracy": acc, "macro_f1": mf1}


def plot_confusion(cm, labels, title, path):
    n = len(labels)
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.5), max(5, n * 0.45)))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    if n <= 20:
        for i in range(n):
            for j in range(n):
                if cm[i, j]:
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                            color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def load_split_table(out_dir):
    """manifest + split assignment, one row per usable image."""
    out_dir = Path(out_dir)
    return pd.read_csv(out_dir / "splits.csv")


# ----------------------------------------------------------------- YOLO annotations / official splits
_NON_LABEL_TXT = {"classes", "obj", "labels", "readme", "notes", "train", "val", "test", "valid"}
_SPLIT_WORDS = {"train": "train", "training": "train", "val": "val", "valid": "val",
                "validation": "val", "test": "test", "testing": "test"}


def official_split(path, root):
    """'train'/'val'/'test' if a folder in the path says so (Training/, Validation/ ...), else None."""
    for part in Path(path).relative_to(root).parts[:-1]:
        w = _SPLIT_WORDS.get(_clean(part))
        if w:
            return w
    return None


def load_class_names(root):
    """Class names from data.yaml / classes.txt / *.names under root, or None."""
    root = Path(root)
    for f in list(root.rglob("*.yaml")) + list(root.rglob("*.yml")):
        try:
            import yaml
            names = yaml.safe_load(f.read_text(encoding="utf-8", errors="ignore")).get("names")
        except Exception:
            continue
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if names:
            return [str(n) for n in names]
    for pat in ("classes.txt", "obj.names", "*.names", "labels.txt"):
        for f in root.rglob(pat):
            lines = [l.strip() for l in f.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
            if lines:
                return lines
    return None


def index_label_files(root):
    idx = {}
    for f in Path(root).rglob("*.txt"):
        if f.stem.lower() in _NON_LABEL_TXT:
            continue
        idx.setdefault(f.stem, []).append(f)
    return idx


def find_label_file(img, idx):
    """Same-folder .txt, else images/->labels/ mirror, else best stem match elsewhere."""
    img = Path(img)
    same = img.with_suffix(".txt")
    if same.exists():
        return same
    cands = idx.get(img.stem, [])
    if not cands:
        return None
    mirror = [c for c in cands if [("images" if p == "labels" else p) for p in c.parts[:-1]] == list(img.parts[:-1])]
    if mirror:
        return mirror[0]
    shared = lambda c: len(set(c.parts) & set(img.parts))
    return max(cands, key=shared)


def parse_yolo(txt):
    """-> list of (class_id, cx, cy, w, h), normalised coords."""
    out = []
    for line in Path(txt).read_text(encoding="utf-8", errors="ignore").splitlines():
        p = line.split()
        if len(p) >= 5:
            try:
                out.append((int(float(p[0])), *map(float, p[1:5])))
            except ValueError:
                pass
    return out
