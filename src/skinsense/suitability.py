"""M2 - Suitability prediction model.

Predicts P(is_recommended) for a (product, skin type) pair.
* Product-grouped split  -> test products are never seen in training (cold-start).
* Baselines              -> majority, category average, brand average, logistic regression.
* Isotonic calibration   -> "78%" means ~78%.
* Abstention             -> uncertain band or unusual ingredient profile -> "Not enough evidence".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data_prep import SkinData
from .metrics import best_f1_threshold, classification_report, safe_auc

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:  # pragma: no cover - fallback for environments without lightgbm
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGBM = False


def make_gbm(seed: int = C.SEED):
    if HAS_LGBM:
        return LGBMClassifier(
            n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
            class_weight="balanced", random_state=seed, verbose=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
        class_weight="balanced", random_state=seed,
    )


# ----------------------------------------------------------------------------- design matrix

def skin_onehot(skin: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({f"skin__{s}": (skin == s).astype(np.float32) for s in C.SKIN_TYPES},
                        index=skin.index)


def build_matrix(d: SkinData, reviews: pd.DataFrame | None = None,
                 feature_cols: list[str] | None = None) -> pd.DataFrame:
    r = d.reviews if reviews is None else reviews
    pf = d.product_features.reindex(r["product_id"].values)
    pf.index = r.index
    X = pd.concat([skin_onehot(r["skin_type"]), pf], axis=1).astype(np.float32)
    if feature_cols is not None:
        X = X.reindex(columns=feature_cols, fill_value=0.0)
    return X


def product_split(reviews: pd.DataFrame, test_size: float, seed: int):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(reviews, groups=reviews["product_id"]))
    return reviews.index[tr], reviews.index[te]


# ----------------------------------------------------------------------------- model bundle

@dataclass
class SuitabilityModel:
    model: object
    calibrator: IsotonicRegression
    feature_cols: list[str]
    group_cols: list[str]
    nn: NearestNeighbors
    ood_threshold: float
    threshold_not_suitable: float
    report: dict = field(default_factory=dict)

    # raw (uncalibrated) and calibrated scores
    def raw(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.feature_cols])[:, 1]

    def proba(self, X: pd.DataFrame) -> np.ndarray:
        # cap at 2-98%: a review-based preference estimate should never claim certainty
        return np.clip(self.calibrator.predict(self.raw(X)), 0.02, 0.98)

    def ood_distance(self, X: pd.DataFrame) -> np.ndarray:
        dist, _ = self.nn.kneighbors(X[self.group_cols].values, n_neighbors=1)
        return dist[:, 0]

    def decide(self, X: pd.DataFrame) -> pd.DataFrame:
        p = self.proba(X)
        dist = self.ood_distance(X)
        near = np.abs((1 - p) - self.threshold_not_suitable) < C.ABSTAIN_MARGIN
        reason = np.where(dist > self.ood_threshold, "unusual ingredient profile",
                          np.where(near, "too close to the decision boundary", ""))
        return pd.DataFrame({"p_suitable": p, "abstain": reason != "", "abstain_reason": reason},
                            index=X.index)


# ----------------------------------------------------------------------------- training

def train(d: SkinData, seed: int = C.SEED) -> tuple[SuitabilityModel, dict, dict]:
    r = d.reviews
    X = build_matrix(d)
    y = r["is_recommended"].values
    feature_cols = list(X.columns)

    tr_idx, te_idx = product_split(r, C.TEST_SIZE, seed)
    fit_idx, cal_idx = product_split(r.loc[tr_idx], C.CALIBRATION_SIZE, seed + 1)

    gbm = make_gbm(seed).fit(X.loc[fit_idx], y[fit_idx])
    raw_cal = gbm.predict_proba(X.loc[cal_idx])[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_cal, y[cal_idx])
    thr = best_f1_threshold(1 - y[cal_idx], 1 - iso.predict(raw_cal))

    # OOD detector on product function-group profiles of training products
    train_products = d.product_features.loc[r.loc[tr_idx, "product_id"].unique(), d.group_cols]
    nn = NearestNeighbors(n_neighbors=2).fit(train_products.values)
    dist, _ = nn.kneighbors(train_products.values, n_neighbors=2)
    ood_thr = float(np.percentile(dist[:, 1], C.OOD_PERCENTILE))

    sm = SuitabilityModel(gbm, iso, feature_cols, d.group_cols, nn, ood_thr, thr)

    # ---------------- evaluation on held-out (unseen) products
    Xte, yte = X.loc[te_idx], y[te_idx]
    p_raw = sm.raw(Xte)
    p_cal = sm.proba(Xte)
    results = {
        "model": "LightGBM" if HAS_LGBM else "HistGradientBoosting (lightgbm not installed)",
        "split": "GroupShuffleSplit by product (test products unseen)",
        "n_train_reviews": int(len(fit_idx)), "n_calibration_reviews": int(len(cal_idx)),
        "n_test_reviews": int(len(te_idx)),
        "n_test_products": int(r.loc[te_idx, "product_id"].nunique()),
        "skinsense_uncalibrated": classification_report(yte, p_raw),
        "skinsense_calibrated": classification_report(yte, p_cal, thr),
    }

    # ---- baselines (all fitted on training products only)
    tr = r.loc[tr_idx].copy()
    te = r.loc[te_idx].copy()
    prior = tr["is_recommended"].mean()
    results["baseline_majority"] = classification_report(yte, np.full(len(yte), prior))
    for name, col in [("baseline_category_avg", "secondary_category"),
                      ("baseline_brand_avg", "brand_name")]:
        key = d.products[col]
        tr["k"] = tr["product_id"].map(key); te["k"] = te["product_id"].map(key)
        rate = tr.groupby("k")["is_recommended"].mean()
        results[name] = classification_report(yte, te["k"].map(rate).fillna(prior).values)
    tr["k"] = tr["product_id"].map(d.products["secondary_category"]) + "|" + tr["skin_type"]
    te["k"] = te["product_id"].map(d.products["secondary_category"]) + "|" + te["skin_type"]
    rate = tr.groupby("k")["is_recommended"].mean()
    results["baseline_category_x_skin_avg"] = classification_report(
        yte, te["k"].map(rate).fillna(prior).values)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1,
                                                            class_weight="balanced"))
    lr.fit(X.loc[tr_idx], y[tr_idx])
    results["baseline_logistic_regression"] = classification_report(
        yte, lr.predict_proba(Xte)[:, 1])

    # ---- abstention analysis
    dec = sm.decide(Xte)
    ans = ~dec["abstain"].values
    pred_ok = ((1 - p_cal) >= thr).astype(int) == (1 - yte)       # decision correct?
    results["abstention"] = {
        "coverage": float(ans.mean()),
        "decision_accuracy_all": float(pred_ok.mean()),
        "decision_accuracy_answered": float(pred_ok[ans].mean()),
        "decision_accuracy_abstained": float(pred_ok[~ans].mean()) if (~ans).sum() else None,
        "auroc_answered": safe_auc(yte[ans], p_cal[ans]),
        "reasons": dec["abstain_reason"].replace("", "answered").value_counts().to_dict(),
    }

    # ---- cold-start breakdown: by how many reviews a test product has
    counts = r["product_id"].value_counts()
    bucket = pd.cut(te["product_id"].map(counts), [0, 10, 50, np.inf],
                    labels=["<10 reviews", "10-50 reviews", ">50 reviews"])
    results["cold_start_by_review_count"] = {
        str(b): {"auroc": safe_auc(yte[(bucket == b).values], p_cal[(bucket == b).values]),
                 "n": int((bucket == b).sum())}
        for b in bucket.cat.categories
    }
    sm.report = results

    splits = {"train": tr_idx, "fit": fit_idx, "cal": cal_idx, "test": te_idx}
    return sm, results, splits


# ----------------------------------------------------------------------------- inference

def predict_for(sm: SuitabilityModel, d_features: pd.DataFrame, product_id: str,
                skin_type: str) -> dict:
    row = pd.DataFrame({"product_id": [product_id], "skin_type": [skin_type]})
    pf = d_features.reindex([product_id]); pf.index = row.index
    X = pd.concat([skin_onehot(row["skin_type"]), pf], axis=1).reindex(
        columns=sm.feature_cols, fill_value=0.0).astype(np.float32)
    dec = sm.decide(X).iloc[0]
    return {"product_id": product_id, "skin_type": skin_type,
            "p_suitable": float(dec["p_suitable"]), "abstain": bool(dec["abstain"]),
            "abstain_reason": dec["abstain_reason"]}


def suitability_table(sm: SuitabilityModel, product_features: pd.DataFrame) -> pd.DataFrame:
    """Precompute calibrated suitability + abstention for every product x skin type.
    Makes the app/chat instant (lookups instead of model calls)."""
    parts = []
    for st in C.SKIN_TYPES:
        r = pd.DataFrame({"skin_type": st}, index=product_features.index)
        X = pd.concat([skin_onehot(r["skin_type"]), product_features], axis=1).reindex(
            columns=sm.feature_cols, fill_value=0.0).astype(np.float32)
        dec = sm.decide(X)
        dec.insert(0, "skin_type", st)
        parts.append(dec)
    t = pd.concat(parts)
    t.index.name = "product_id"
    return t.reset_index()
