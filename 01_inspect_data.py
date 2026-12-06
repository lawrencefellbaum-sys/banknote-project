"""Step 1 - find images, infer labels, run EDA, write outputs/manifest.csv.

Run:  python 01_inspect_data.py
Optional: --label-mode filename   (if a dataset has all images in one folder, labelled by file name)
Check the printed class list! If labels look wrong, adjust the folder layout or use --label-mode.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from common import (find_images, find_label_file, index_label_files, infer_raw_label,
                    load_class_names, load_rgb, normalize_denom, official_split,
                    parse_yolo, path_flags, sort_labels)

ap = argparse.ArgumentParser()
ap.add_argument("--label-mode", default="folder", choices=["folder", "filename"])
args = ap.parse_args()

out = Path(config.OUT_DIR); (out / "eda").mkdir(parents=True, exist_ok=True)

rows, bad = [], []
for ds, cfg in config.DATASETS.items():
    root = Path(cfg["root"])
    print(f"\n== {ds}: {root}")
    try:
        paths = find_images(root)
    except FileNotFoundError as e:
        print("  SKIPPED:", e); continue
    print(f"  {len(paths)} image files")
    fmt = cfg.get("format", "folder")
    names, lab_idx, no_label, bad_cls = None, None, 0, 0
    if fmt == "yolo":
        lab_idx = index_label_files(root)
        names = load_class_names(root)
        if names:
            print(f"  class names found in dataset files: {names}")
        else:
            names = cfg.get("class_names")
            print(f"  WARNING: no classes.txt/data.yaml found - using config.py class_names:\n  {names}\n"
                  "  Check class id -> denomination against outputs/eda/samples_*.png !")
    for p in paths:
        try:
            im = load_rgb(p)
        except Exception as e:  # corrupt / unreadable
            bad.append((str(p), repr(e))); continue
        extra = {}
        if fmt == "yolo":
            lf = find_label_file(p, lab_idx)
            boxes = parse_yolo(lf) if lf else []
            if not boxes:
                no_label += 1; continue
            if any(b[0] >= len(names) for b in boxes):
                bad_cls += 1; continue
            main = max(boxes, key=lambda b: b[3] * b[4])          # largest box = the note
            raw = names[main[0]]
            extra = dict(n_boxes=len(boxes), multi_class=len({b[0] for b in boxes}) > 1,
                         box_cx=main[1], box_cy=main[2], box_w=main[3], box_h=main[4],
                         box_area=main[3] * main[4])
        else:
            raw = infer_raw_label(p, root, args.label_mode)
        a = np.asarray(im)
        gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (256, 256))
        denom = normalize_denom(raw)
        side, folded = path_flags(p.relative_to(root))
        rows.append(dict(
            path=str(p), dataset=ds, currency=cfg["currency"], raw_label=raw, denom=denom,
            label=f"{cfg['currency']}_{denom}", side=side, folded=folded,
            official_split=official_split(p, root),
            width=im.width, height=im.height,
            brightness=float(small.mean()),
            contrast=float(small.std()),
            blur=float(cv2.Laplacian(small, cv2.CV_64F).var()),  # low = blurry
            **extra,
        ))
    if fmt == "yolo":
        print(f"  skipped: {no_label} images without a usable .txt annotation, {bad_cls} with class id out of range")

if not rows:
    raise SystemExit("No images found - check the paths in config.py")

df = pd.DataFrame(rows)
df.to_csv(out / "manifest.csv", index=False)
if bad:
    pd.DataFrame(bad, columns=["path", "error"]).to_csv(out / "corrupt_images.csv", index=False)
    print(f"\n{len(bad)} unreadable images listed in corrupt_images.csv")

# ---- console summary
print("\n=== Summary ===")
print(df.groupby("dataset").agg(images=("path", "size"), classes=("label", "nunique"),
                                 w_med=("width", "median"), h_med=("height", "median")))
for ds, g in df.groupby("dataset"):
    vc = g["label"].value_counts()
    print(f"\n{ds}: class counts (imbalance ratio max/min = {vc.max() / vc.min():.1f})")
    print(vc.reindex(sort_labels(vc.index)).to_string())
    print("  raw folder names -> label (verify!):")
    print(g.drop_duplicates("raw_label")[["raw_label", "label"]].head(40).to_string(index=False))
print("\nofficial split by dataset:\n", pd.crosstab(df.dataset, df.official_split.fillna("none")).to_string())
if "multi_class" in df: print("images with >1 distinct class in annotation:", int(df.multi_class.fillna(False).sum()))
print("\nside:", df["side"].value_counts().to_dict(), "| folded-by-path:", int(df["folded"].sum()))

# ---- plots
for ds, g in df.groupby("dataset"):
    vc = g["label"].value_counts().reindex(sort_labels(g["label"].unique()))
    fig, ax = plt.subplots(figsize=(max(6, len(vc) * 0.5), 4))
    vc.plot.bar(ax=ax); ax.set_title(f"{ds}: images per class"); fig.tight_layout()
    fig.savefig(out / "eda" / f"class_balance_{ds}.png", dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for ds, g in df.groupby("dataset"):
    axs[0].scatter(g.width, g.height, s=4, alpha=.4, label=ds)
    axs[1].hist(g.brightness, bins=40, alpha=.5, label=ds)
    axs[2].hist(np.log10(g.blur + 1), bins=40, alpha=.5, label=ds)
axs[0].set(title="image size", xlabel="width", ylabel="height")
axs[1].set(title="mean brightness (0-255)"); axs[2].set(title="log10 sharpness (Laplacian var)")
for a in axs: a.legend()
fig.tight_layout(); fig.savefig(out / "eda" / "image_quality.png", dpi=130); plt.close(fig)

# sample grid: up to 3 images for each of up to 14 classes per dataset
for ds, g in df.groupby("dataset"):
    labs = sort_labels(g["label"].unique())[:14]
    fig, axs = plt.subplots(len(labs), 3, figsize=(7, 2.0 * len(labs)), squeeze=False)
    for i, l in enumerate(labs):
        sub = g[g.label == l].sample(min(3, (g.label == l).sum()), random_state=config.SEED)
        for j in range(3):
            axs[i][j].axis("off")
            if j < len(sub):
                axs[i][j].imshow(load_rgb(sub.iloc[j].path, 224))
                if j == 0: axs[i][j].set_title(l, fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(out / "eda" / f"samples_{ds}.png", dpi=90); plt.close(fig)

print(f"\nSaved manifest + EDA plots to {out.resolve()}")
