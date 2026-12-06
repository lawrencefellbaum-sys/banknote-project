"""Step 5 (Update 3) - fine-tune MobileNetV2 with augmentation.

Augmentations match the proposal: rotation, brightness/contrast, blur, occlusion (random erasing).
Phase 1: train only the new head for --warmup epochs; Phase 2: unfreeze everything.
Model selection = best validation macro-F1. Test set is touched once, at the end.

Run:  python 05_finetune_mobilenet.py --epochs 15
      python 05_finetune_mobilenet.py --epochs 15 --datasets bangla   (single dataset)
"""
import argparse
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

import config
from common import evaluate, load_rgb, sort_labels, tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3, help="head lr; backbone uses lr/10")
ap.add_argument("--img", type=int, default=224)
ap.add_argument("--datasets", nargs="*", default=None, help="subset of datasets (default: all)")
ap.add_argument("--no-aug", action="store_true", help="ablation: disable augmentation")
ap.add_argument("--name", default="mobilenet_finetuned")
args = ap.parse_args()

torch.manual_seed(config.SEED); np.random.seed(config.SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
out = Path(config.OUT_DIR); res = out / "finetune"; res.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(out / "splits.csv")
if args.datasets:
    df = df[df.dataset.isin(args.datasets)].reset_index(drop=True)
labels = sort_labels(df.label.unique())
l2i = {l: i for i, l in enumerate(labels)}
print(f"{len(df)} images, {len(labels)} classes, device={dev}")

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = T.Compose([
    T.RandomResizedCrop(args.img, scale=(0.6, 1.0), ratio=(0.8, 1.25)),   # partial views
    T.RandomRotation(25),
    T.ColorJitter(brightness=0.5, contrast=0.4, saturation=0.3, hue=0.03),  # lighting
    T.RandomApply([T.GaussianBlur(7, sigma=(0.1, 3.0))], p=0.3),            # blur
    T.ToTensor(), norm,
    T.RandomErasing(p=0.4, scale=(0.02, 0.2), value="random"),              # occlusion
]) if not args.no_aug else T.Compose([T.Resize((args.img, args.img)), T.ToTensor(), norm])
eval_tf = T.Compose([T.Resize((args.img, args.img)), T.ToTensor(), norm])
# NOTE: no horizontal flips - they would turn notes into mirror images that never occur in real use.

class DS(Dataset):
    def __init__(self, d, tf): self.d, self.tf = d.reset_index(drop=True), tf
    def __len__(self): return len(self.d)
    def __getitem__(self, i):
        r = self.d.iloc[i]
        return self.tf(load_rgb(r.path)), l2i[r.label]

parts = {s: df[df.split == s] for s in ["train", "val", "test"]}
nw = 0 if os.name == "nt" else 2   # Windows: worker processes need a __main__ guard
loaders = {
    "train": DataLoader(DS(parts["train"], train_tf), args.bs, shuffle=True, num_workers=nw, drop_last=True),
    "val":   DataLoader(DS(parts["val"], eval_tf), 64, num_workers=nw),
    "test":  DataLoader(DS(parts["test"], eval_tf), 64, num_workers=nw),
}

net = torchvision.models.mobilenet_v2(weights=torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1)
net.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, len(labels)))
net.to(dev)

# class weights for imbalance
cnt = parts["train"].label.value_counts().reindex(labels).values.astype(float)
w = torch.tensor(cnt.sum() / (len(labels) * cnt), dtype=torch.float32, device=dev)
crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)

def set_backbone(trainable):
    for p in net.features.parameters():
        p.requires_grad = trainable

def make_opt():
    groups = [{"params": net.classifier.parameters(), "lr": args.lr}]
    if any(p.requires_grad for p in net.features.parameters()):
        groups.append({"params": net.features.parameters(), "lr": args.lr / 10})
    return torch.optim.AdamW(groups, weight_decay=1e-4)

@torch.no_grad()
def predict(loader):
    net.eval(); ps, ys = [], []
    for x, y in loader:
        ps.append(net(x.to(dev)).argmax(1).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)

scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
best_f1, hist = -1, []
set_backbone(False); opt = make_opt()
sched = None
for ep in range(1, args.epochs + 1):
    if ep == args.warmup + 1:                       # phase 2: unfreeze + cosine schedule
        set_backbone(True); opt = make_opt()
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs - args.warmup)
    net.train(); t0, tot = time.time(), 0.0
    for x, y in tqdm(loaders["train"], desc=f"epoch {ep}/{args.epochs}", leave=False):
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev, enabled=dev == "cuda"):
            loss = crit(net(x), y)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        tot += loss.item() * len(y)
    if sched: sched.step()
    yv, pv = predict(loaders["val"])
    f1 = f1_score(yv, pv, average="macro"); acc = (yv == pv).mean()
    hist.append(dict(epoch=ep, train_loss=tot / (len(loaders["train"]) * args.bs), val_acc=acc, val_macro_f1=f1))
    print(f"epoch {ep:>2}  loss {hist[-1]['train_loss']:.4f}  val acc {acc:.4f}  macro-F1 {f1:.4f}  ({time.time()-t0:.0f}s)")
    if f1 > best_f1:
        best_f1 = f1; torch.save({"state": net.state_dict(), "labels": labels}, res / f"{args.name}.pt")
pd.DataFrame(hist).to_csv(res / f"{args.name}_history.csv", index=False)

# ---- final evaluation with the best-val checkpoint
net.load_state_dict(torch.load(res / f"{args.name}.pt", map_location=dev)["state"])
rows = []
for split in ["val", "test"]:
    y, p = predict(loaders[split])
    yt, pt = np.array(labels)[y], np.array(labels)[p]
    rows.append(evaluate(yt, pt, labels, args.name, res, split))
    if split == "test":
        pd.DataFrame({"path": parts["test"].path.values, "true": yt, "pred": pt}
                     ).to_csv(res / f"preds_{args.name}.csv", index=False)
pd.DataFrame(rows).to_csv(res / f"{args.name}_summary.csv", index=False)
