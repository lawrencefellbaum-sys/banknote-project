"""Step 3 - Baselines 1 & 2.

  Baseline 1: majority-class predictor
  Baseline 2: logistic regression on (a) downsampled pixels, (b) HSV colour histogram, (c) HOG
              (+ all three concatenated)
Features are cached in outputs/features_classic.npz. Predictions saved for error analysis.

Run:  python 03_baselines.py
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from common import evaluate, load_rgb, sort_labels, tqdm

out = Path(config.OUT_DIR); res = out / "baselines"; res.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(out / "splits.csv")
labels = sort_labels(df.label.unique())

# ---------------------------------------------------------------- features
def hog_features(gray, cell=16, bins=9):
    """Plain-NumPy HOG (unsigned gradients, 2x2-cell blocks, L2 norm). """
    g = gray.astype(np.float32) / 255.0
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0) / (180.0 / bins)
    b = np.minimum(ang.astype(int), bins - 1)
    ch, cw = g.shape[0] // cell, g.shape[1] // cell
    cid = (np.arange(g.shape[0])[:, None] // cell).clip(max=ch - 1) * cw + \
          (np.arange(g.shape[1])[None, :] // cell).clip(max=cw - 1)
    hist = np.bincount((cid * bins + b).ravel(), weights=mag.ravel(),
                       minlength=ch * cw * bins).reshape(ch, cw, bins)
    out = []
    for i in range(ch - 1):
        for j in range(cw - 1):
            v = hist[i:i + 2, j:j + 2].ravel()
            out.append(v / np.sqrt((v ** 2).sum() + 1e-6))
    return np.concatenate(out).astype(np.float32)


def feats(path):
    im = np.asarray(load_rgb(path, config.HOG_SIZE))                       # RGB uint8
    pix = cv2.resize(im, (config.PIXEL_SIZE,) * 2, interpolation=cv2.INTER_AREA).astype(np.float32).ravel() / 255
    hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    ch = cv2.calcHist([hsv], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    ch /= ch.sum() + 1e-9
    hg = hog_features(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))
    return pix, ch, hg

cache = out / "features_classic.npz"
if cache.exists() and len(np.load(cache, allow_pickle=True)["paths"]) == len(df) \
        and (np.load(cache, allow_pickle=True)["paths"] == df.path.values).all():
    z = np.load(cache, allow_pickle=True); P, C, G = z["pix"], z["col"], z["hog"]
    print("loaded cached features")
else:
    f = [feats(p) for p in tqdm(df.path, desc="features")]
    P, C, G = (np.stack(x) for x in zip(*f))
    np.savez_compressed(cache, paths=df.path.values, pix=P, col=C, hog=G)
FEATS = {"pixels": P, "colorhist": C, "hog": G, "all": np.hstack([P, C, G])}

tr, va, te = [(df.split == s).values for s in ["train", "val", "test"]]
y = df.label.values
summary, models = [], {}

# ---------------------------------------------------------------- baseline 1
dummy = DummyClassifier(strategy="most_frequent").fit(P[tr], y[tr])
models["majority"] = (dummy, P)

# ---------------------------------------------------------------- baseline 2
for name, X in FEATS.items():
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=2000, C=0.1))
    print(f"fitting logreg on {name} {X.shape} ...")
    clf.fit(X[tr], y[tr])
    models[f"logreg_{name}"] = (clf, X)

for name, (clf, X) in models.items():
    for split, m in [("val", va), ("test", te)]:
        pred = clf.predict(X[m])
        summary.append(evaluate(y[m], pred, labels, name, res, split))
        if split == "test":
            pd.DataFrame({"path": df.path[m].values, "true": y[m], "pred": pred}
                         ).to_csv(res / f"preds_{name}.csv", index=False)

s = pd.DataFrame(summary)
s.to_csv(res / "baseline_summary.csv", index=False)
print("\n", s.pivot(index="model", columns="split", values=["accuracy", "macro_f1"]).round(4).to_string())