"""Collect every *_summary.csv into one results table (outputs/all_results.csv)."""
from pathlib import Path

import pandas as pd

import config

out = Path(config.OUT_DIR)
frames = [pd.read_csv(f) for f in out.rglob("*summary.csv")]
t = pd.concat(frames).drop_duplicates(["model", "split"])
w = t.pivot(index="model", columns="split", values=["accuracy", "macro_f1"]).round(4)
w = w.sort_values(("macro_f1", "test"), ascending=False)
w.to_csv(out / "all_results.csv")
print(w.to_string())
