"""M8 - Fairness audit across skin tones (product model and image model)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import ece, safe_auc


def by_group(y, p, groups, min_n: int = 200) -> tuple[pd.DataFrame, dict]:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "g": np.asarray(groups)})
    df = df[df["g"].notna() & (df["g"].astype(str) != "") & (df["g"].astype(str) != "nan")]
    rows = []
    for g, s in df.groupby("g"):
        if len(s) < min_n:
            continue
        rows.append({"group": g, "n": len(s), "positive_rate": float(s["y"].mean()),
                     "auroc": safe_auc(s["y"], s["p"]), "ece": ece(s["y"], s["p"]),
                     "mean_pred": float(s["p"].mean())})
    t = pd.DataFrame(rows, columns=["group", "n", "positive_rate", "auroc", "ece", "mean_pred"])
    t = t.sort_values("n", ascending=False).reset_index(drop=True)
    gap = {}
    if len(t) >= 2:
        gap = {"auroc_gap": float(t["auroc"].max() - t["auroc"].min()),
               "worst_group": str(t.loc[t["auroc"].idxmin(), "group"]),
               "best_group": str(t.loc[t["auroc"].idxmax(), "group"]),
               "ece_gap": float(t["ece"].max() - t["ece"].min())}
    return t, gap


def accuracy_by_group(y_true, y_pred, groups) -> pd.DataFrame:
    df = pd.DataFrame({"y": y_true, "yhat": y_pred, "g": groups})
    return (df.assign(correct=lambda d: d["y"] == d["yhat"]).groupby("g")
            .agg(n=("correct", "size"), accuracy=("correct", "mean")).reset_index())
