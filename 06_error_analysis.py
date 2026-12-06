"""Step 6 - error analysis for any predictions file.

Breaks test performance down by currency, side (front/back), folded vs flat, lighting
(brightness terciles), sharpness (blur terciles); lists the most confused denomination pairs
and flags "costly" confusions (e.g. 5 -> 50, i.e. predicting a denomination >= 5x too large/small).

Run:  python 06_error_analysis.py --preds outputs/finetune/preds_mobilenet_finetuned.csv
      python 06_error_analysis.py --preds outputs/baselines/preds_logreg_all.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

import config
from common import load_rgb

ap = argparse.ArgumentParser()
ap.add_argument("--preds", required=True)
ap.add_argument("--cost-ratio", type=float, default=5.0,
                help="same-currency confusion where denominations differ by >= this factor is 'costly'")
args = ap.parse_args()

out = Path(config.OUT_DIR)
name = Path(args.preds).stem.replace("preds_", "")
ea = out / "error_analysis" / name; ea.mkdir(parents=True, exist_ok=True)

p = pd.read_csv(args.preds)
m = pd.read_csv(out / "splits.csv")
d = p.merge(m, on="path", how="left")
d["correct"] = d.true == d.pred
print(f"{name}: n={len(d)}  acc={d.correct.mean():.4f}  macro-F1={f1_score(d.true, d.pred, average='macro'):.4f}")

# condition buckets (terciles computed on the whole manifest so groups are comparable)
def tercile(col, names):
    q = m[col].quantile([1 / 3, 2 / 3]).values
    return pd.cut(d[col], [-np.inf, q[0], q[1], np.inf], labels=names)
d["lighting"] = tercile("brightness", ["dark", "medium", "bright"])
d["sharpness"] = tercile("blur", ["blurry", "medium", "sharp"])
d["folded"] = d.folded.map({True: "folded/crumpled", False: "flat/unlabelled"})

rows = []
for col in ["currency", "dataset", "side", "folded", "lighting", "sharpness"]:
    for v, g in d.groupby(col, observed=True):
        rows.append(dict(factor=col, group=v, n=len(g), accuracy=g.correct.mean(),
                         macro_f1=f1_score(g.true, g.pred, average="macro", zero_division=0)))
cond = pd.DataFrame(rows)
cond.to_csv(ea / "by_condition.csv", index=False)
print("\nPerformance by condition:\n", cond.round(3).to_string(index=False))
gap = cond.groupby("factor").accuracy.agg(lambda s: s.max() - s.min())
print("\nlargest accuracy gap inside each factor:\n", gap.round(3).to_string())

# plot
fig, ax = plt.subplots(figsize=(9, max(3, 0.32 * len(cond))))
lab = cond.factor + ": " + cond.group.astype(str) + "  (n=" + cond.n.astype(str) + ")"
ax.barh(lab[::-1], cond.accuracy[::-1]); ax.set_xlim(0, 1.0); ax.set_xlabel("accuracy")
ax.set_title(f"{name}: accuracy by condition"); fig.tight_layout()
fig.savefig(ea / "by_condition.png", dpi=130); plt.close(fig)

# most confused pairs
err = d[~d.correct]
pairs = err.groupby(["true", "pred"]).size().sort_values(ascending=False).rename("count").reset_index()
def denom(l): return float(l.rpartition("_")[2]) if l.rpartition("_")[2].isdigit() else np.nan
def cost_flag(r):
    ct, cp = r.true.rpartition("_")[0], r.pred.rpartition("_")[0]
    if ct != cp:
        return "cross-currency"
    a, b = denom(r.true), denom(r.pred)
    if np.isnan(a) or np.isnan(b):
        return ""
    return "COSTLY" if max(a, b) / max(min(a, b), 1e-9) >= args.cost_ratio else ""
if len(pairs):
    pairs["note"] = pairs.apply(cost_flag, axis=1)
pairs.to_csv(ea / "confused_pairs.csv", index=False)
print("\nTop confused pairs (true -> pred):\n", pairs.head(15).to_string(index=False))
if len(pairs):
    costly = pairs[pairs.note == "COSTLY"]
    print(f"\ncostly confusions (>= {args.cost_ratio:g}x apart): {len(costly)} pairs, {int(costly['count'].sum())} test images")

# gallery of misclassified images
sel = err.sample(min(24, len(err)), random_state=config.SEED) if len(err) else err
if len(sel):
    cols = 6; rws = int(np.ceil(len(sel) / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(cols * 2.2, rws * 2.5), squeeze=False)
    for a in axs.ravel(): a.axis("off")
    for a, (_, r) in zip(axs.ravel(), sel.iterrows()):
        a.imshow(load_rgb(r.path, 224)); a.set_title(f"T:{r.true}\nP:{r.pred}", fontsize=7)
    fig.tight_layout(); fig.savefig(ea / "misclassified_gallery.png", dpi=100); plt.close(fig)
print("\nSaved to", ea.resolve())
