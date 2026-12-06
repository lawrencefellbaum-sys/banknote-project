"""Step 2 - near-duplicate detection + leak-free train/val/test split.

Per dataset:
  * official Training + Validation folders (Kazakhstan)  -> train = official Training (untouched);
        official Validation is split ~half/half (group-aware, stratified) into val and test,
        giving roughly 70/15/15 as in the proposal.
  * official train/val/test all present                   -> used as is.
  * official train + test only                            -> val carved out of train.
  * no official split (Bangla)                            -> pooled with other such datasets and
        split 70/15/15 stratified by class.
Near-duplicates (dHash distance <= config.DUP_HAMMING_THRESHOLD) share a group and are never split
apart. Images in val/test that have a near-duplicate in train are DROPPED (reported, listed in
outputs/dropped_leaks.csv); use --keep-leaks to keep the official assignment unchanged.

Output: outputs/splits.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config
from common import dhash

ap = argparse.ArgumentParser()
ap.add_argument("--keep-leaks", action="store_true", help="keep eval images that duplicate a train image")
args = ap.parse_args()

out = Path(config.OUT_DIR)
df = pd.read_csv(out / "manifest.csv")
print(f"{len(df)} images, {df.label.nunique()} classes")

vc = df.label.value_counts()
tiny = vc[vc < 7].index
if len(tiny):
    print("Dropping classes with <7 images:", list(tiny))
    df = df[~df.label.isin(tiny)].reset_index(drop=True)

# ---------------------------------------------------------------- near-duplicate groups
H = np.stack([dhash(p) for p in df.path]).astype(np.float32)
n = len(H)
parent = np.arange(n)
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i
pairs = 0
for s in range(0, n, 1000):
    blk = H[s:s + 1000]
    dist = 64 - (blk @ H.T + (1 - blk) @ (1 - H).T)
    ii, jj = np.where(dist <= config.DUP_HAMMING_THRESHOLD)
    for a, b in zip(ii + s, jj):
        if a < b:
            ra, rb = find(a), find(b)
            if ra != rb: parent[ra] = rb
            pairs += 1
df["dup_group"] = [find(i) for i in range(n)]
gsize = df.groupby("dup_group").path.transform("size")
print(f"near-duplicate pairs: {pairs}; images in a duplicate group: {(gsize > 1).sum()} ({(gsize > 1).mean():.1%})")
print(f"duplicate groups spanning >1 class: {(df.groupby('dup_group').label.nunique() > 1).sum()}")

def sgkf(sub, k, seed_offset=0):
    """first fold of a stratified group k-fold -> (rest_index, fold_index) as df labels"""
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=config.SEED + seed_offset)
    a, b = next(cv.split(sub, sub.label.values, sub.dup_group.values))
    return sub.index[a], sub.index[b]

# ---------------------------------------------------------------- assign splits
df["split"] = ""
pooled = []
for ds, g in df.groupby("dataset"):
    off = set(g.official_split.dropna().unique())
    has_all = g.official_split.notna().all()
    if has_all and {"train", "val", "test"} <= off:
        print(f"[{ds}] using official train/val/test as is")
        df.loc[g.index, "split"] = g.official_split
    elif has_all and off == {"train", "val"}:
        print(f"[{ds}] official train kept; official val ({(g.official_split == 'val').sum()}) split into val/test")
        df.loc[g.index[g.official_split == "train"], "split"] = "train"
        pool = g[g.official_split == "val"]
        a, b = sgkf(pool, 2)
        df.loc[a, "split"] = "val"; df.loc[b, "split"] = "test"
    elif has_all and off == {"train", "test"}:
        print(f"[{ds}] official test kept; val carved from official train")
        df.loc[g.index[g.official_split == "test"], "split"] = "test"
        pool = g[g.official_split == "train"]
        a, b = sgkf(pool, 6)
        df.loc[a, "split"] = "train"; df.loc[b, "split"] = "val"
    else:
        print(f"[{ds}] no usable official split -> pooled 70/15/15")
        pooled.append(g)
if pooled:
    P = pd.concat(pooled)
    rest, test = sgkf(P, 7)
    tr, va = sgkf(df.loc[rest], 6, 1)
    df.loc[tr, "split"] = "train"; df.loc[va, "split"] = "val"; df.loc[test, "split"] = "test"
assert (df.split != "").all()

# ---------------------------------------------------------------- leakage: eval images duplicated in train
tr_groups = set(df[df.split == "train"].dup_group)
leak = df[(df.split != "train") & df.dup_group.isin(tr_groups)]
print(f"\neval images with a near-duplicate in train: {len(leak)} "
      f"({len(leak) / max((df.split != 'train').sum(), 1):.1%} of val+test)")
if len(leak):
    print(leak.groupby(["dataset", "split"]).size().to_string())
    leak.to_csv(out / "dropped_leaks.csv" if not args.keep_leaks else out / "leaks_kept.csv", index=False)
    if not args.keep_leaks:
        df = df.drop(leak.index)
        print("-> dropped them from val/test (rerun with --keep-leaks to keep the official assignment)")
        print("   REPORT THIS: the official split contained near-duplicates across train/validation.")

# ---------------------------------------------------------------- report
for a, b in [("train", "test"), ("train", "val"), ("val", "test")]:
    if not args.keep_leaks:
        assert not (set(df[df.split == a].dup_group) & set(df[df.split == b].dup_group)), f"leak {a}/{b}"
print("\nsplit sizes:\n", df.split.value_counts().to_string())
print("\nper-dataset split counts:\n", pd.crosstab(df.dataset, df.split).to_string())
print("\nclasses missing from a split:",
      {s: sorted(set(df.label) - set(df[df.split == s].label)) for s in ["train", "val", "test"]})
small = df[df.split != "train"].label.value_counts()
print("classes with <10 images in val+test (per-class recall will be noisy):", list(small[small < 10].index))

df.to_csv(out / "splits.csv", index=False)
print("\nSaved", out / "splits.csv")
