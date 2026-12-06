"""Step 4 - Baseline 3: frozen ImageNet MobileNetV2 + linear head (no fine-tuning).

Embeddings (1280-d, pooled) are extracted once with the frozen backbone; the linear head is a
multinomial logistic regression on top (equivalent to training only a linear layer).
Run:  python 04_frozen_mobilenet.py          (GPU recommended, CPU works)
"""
import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

import config
from weights import load_mobilenet_v2
from common import evaluate, load_rgb, sort_labels, tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=None, help="path to mobilenet_v2-b0353104.pth if auto-download is blocked")
args = ap.parse_args()

out = Path(config.OUT_DIR); res = out / "baselines"; res.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(out / "splits.csv")
labels = sort_labels(df.label.unique())
dev = "cuda" if torch.cuda.is_available() else "cpu"

tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

class DS(Dataset):
    def __len__(self): return len(df)
    def __getitem__(self, i): return tf(load_rgb(df.path.iloc[i]))

net = load_mobilenet_v2(args.weights)
net.classifier = torch.nn.Identity()
net.eval().to(dev)

cache = out / "features_mobilenet.npy"
if cache.exists() and len(np.load(cache)) == len(df):
    X = np.load(cache); print("loaded cached embeddings")
else:
    chunks = []
    with torch.no_grad():
        for xb in tqdm(DataLoader(DS(), batch_size=64, num_workers=0 if os.name == "nt" else 2), desc="embedding"):
            chunks.append(net(xb.to(dev)).cpu().numpy())
    X = np.concatenate(chunks); np.save(cache, X)

tr, va, te = [(df.split == s).values for s in ["train", "val", "test"]]
y = df.label.values
sc = StandardScaler().fit(X[tr])
clf = LogisticRegression(max_iter=3000, C=0.5).fit(sc.transform(X[tr]), y[tr])

rows = []
for split, m in [("val", va), ("test", te)]:
    pred = clf.predict(sc.transform(X[m]))
    rows.append(evaluate(y[m], pred, labels, "mobilenet_frozen", res, split))
    if split == "test":
        pd.DataFrame({"path": df.path[m].values, "true": y[m], "pred": pred}
                     ).to_csv(res / "preds_mobilenet_frozen.csv", index=False)
pd.DataFrame(rows).to_csv(res / "mobilenet_frozen_summary.csv", index=False)