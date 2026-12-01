"""Evidence Confidence Engine.

Unifies four kinds of uncertainty into one understandable confidence level with reasons:

| Category      | Signal                                                   | Reason shown to the user                       |
|---------------|----------------------------------------------------------|------------------------------------------------|
| Data          | number of reviews for the product (and skin type)        | "Limited reviews"                              |
| Model         | spread of a product-bootstrap ensemble (5 models)        | "Prediction is unstable across models"         |
| Input         | share of INCI ingredients we could recognise / map       | "Ingredient list incompletely mapped"          |
| Distribution  | distance to nearest training product (function profile)  | "Formulation differs from the training data"   |
| Decision      | closeness to the decision threshold                      | "Borderline prediction"                        |

Evaluated with risk-coverage curves: accuracy should rise as low-confidence cases are set aside.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data_prep import SkinData
from .metrics import safe_auc
from .suitability import SuitabilityModel, build_matrix, make_gbm, skin_onehot

N_MEMBERS = 5


def _small_gbm(seed):
    m = make_gbm(seed)
    if hasattr(m, "n_estimators"):
        m.set_params(n_estimators=200)
    else:
        m.set_params(max_iter=120)
    return m


class ConfidenceEngine:
    def __init__(self):
        self.members = []
        self.std_hi = self.std_med = 0.0

    # ------------------------------------------------------------------ fit
    def fit(self, d: SkinData, sm: SuitabilityModel, splits: dict, seed: int = C.SEED) -> "ConfidenceEngine":
        X = build_matrix(d)[sm.feature_cols]
        y = d.reviews["is_recommended"].values
        fit_idx = splits["fit"]
        by_prod = pd.Series(fit_idx, index=d.reviews.loc[fit_idx, "product_id"].values).groupby(level=0) \
            .apply(lambda s: s.values)
        prods = by_prod.index.values
        rng = np.random.default_rng(seed)
        for k in range(N_MEMBERS):
            boot = rng.choice(prods, len(prods), replace=True)
            idx = np.concatenate([by_prod[p] for p in boot])
            self.members.append(_small_gbm(seed + 100 + k).fit(X.loc[idx], y[idx]))
        cal_std = self.member_std(sm, X.loc[splits["cal"]])
        self.std_med, self.std_hi = (float(np.percentile(cal_std, 75)), float(np.percentile(cal_std, 92)))

        # data + input evidence per product
        counts = d.interactions["product_id"].value_counts() if d.interactions is not None \
            else d.reviews["product_id"].value_counts()
        self.n_reviews = counts.reindex(d.product_features.index).fillna(0).astype(int)
        known = set(c[5:] for c in d.ingredient_cols) | {i for i, g in d.ingredient_to_groups.items() if g}
        self.mapping = d.products["inci"].apply(
            lambda lst: float(np.mean([i in known for i in lst])) if len(lst) else 0.0)
        return self

    def member_std(self, sm: SuitabilityModel, X: pd.DataFrame) -> np.ndarray:
        preds = np.stack([np.clip(sm.calibrator.predict(m.predict_proba(X[sm.feature_cols])[:, 1]), 0.02, 0.98)
                          for m in self.members])
        return preds.std(0)

    # ------------------------------------------------------------------ scoring
    def assess(self, sm: SuitabilityModel, X: pd.DataFrame, product_ids) -> pd.DataFrame:
        p = sm.proba(X)
        std = self.member_std(sm, X)
        dist = sm.ood_distance(X)
        pid = pd.Index(product_ids)
        n_rev = self.n_reviews.reindex(pid).fillna(0).values
        mapping = self.mapping.reindex(pid).fillna(0).values
        margin = np.abs((1 - p) - sm.threshold_not_suitable)

        pen = (0.30 * np.clip(std / max(self.std_hi, 1e-6), 0, 1.5)
               + 0.25 * (dist > sm.ood_threshold)
               + 0.20 * np.clip((0.8 - mapping) / 0.4, 0, 1)
               + 0.15 * np.clip((20 - n_rev) / 20, 0, 1)
               + 0.20 * (margin < C.ABSTAIN_MARGIN))
        score = np.clip(1 - pen, 0, 1)
        level = np.where(score >= 0.75, "High", np.where(score >= 0.5, "Medium", "Low"))

        reasons = []
        for i in range(len(p)):
            r = []
            if n_rev[i] < 20:
                r.append("Limited reviews" if n_rev[i] > 0 else "No reviews yet (prediction from ingredients only)")
            if std[i] > self.std_hi:
                r.append("Prediction is unstable across models")
            if mapping[i] < 0.6:
                r.append("Ingredient list incompletely mapped")
            if dist[i] > sm.ood_threshold:
                r.append("Formulation differs from the training data")
            if margin[i] < C.ABSTAIN_MARGIN:
                r.append("Borderline prediction")
            reasons.append("; ".join(r))
        # abstain only when evidence is genuinely weak; "Medium" is answered with its caveats shown
        abstain = (level == "Low") | (dist > sm.ood_threshold) | (mapping < 0.4)
        return pd.DataFrame({"p_suitable": p, "model_std": std, "ood_distance": dist, "n_reviews": n_rev,
                             "ingredient_mapping": mapping, "confidence_score": score,
                             "confidence": level, "confidence_reasons": reasons, "abstain": abstain},
                            index=X.index)

    def table(self, sm: SuitabilityModel, product_features: pd.DataFrame) -> pd.DataFrame:
        parts = []
        for st in C.SKIN_TYPES:
            r = pd.DataFrame({"skin_type": st}, index=product_features.index)
            X = pd.concat([skin_onehot(r["skin_type"]), product_features], axis=1).reindex(
                columns=sm.feature_cols, fill_value=0.0).astype(np.float32)
            a = self.assess(sm, X, product_features.index)
            a.insert(0, "skin_type", st)
            parts.append(a)
        t = pd.concat(parts)
        t.index.name = "product_id"
        t = t.reset_index()
        t["abstain_reason"] = np.where(t["abstain"], t["confidence_reasons"].replace("", "low confidence"), "")
        return t

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, sm: SuitabilityModel, d: SkinData, test_idx) -> dict:
        X = build_matrix(d).loc[test_idx]
        y = d.reviews.loc[test_idx, "is_recommended"].values
        a = self.assess(sm, X, d.reviews.loc[test_idx, "product_id"].values)
        correct = (((1 - a["p_suitable"].values) >= sm.threshold_not_suitable).astype(int) == (1 - y))
        order = np.argsort(-a["confidence_score"].values, kind="stable")
        curve = []
        for cov in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
            keep = order[: max(int(len(order) * cov), 1)]
            curve.append({"coverage": cov, "accuracy": float(correct[keep].mean()),
                          "auroc": safe_auc(y[keep], a["p_suitable"].values[keep])})
        tiers = {lvl: {"n": int((a["confidence"] == lvl).sum()),
                       "accuracy": float(correct[(a["confidence"] == lvl).values].mean())
                       if (a["confidence"] == lvl).any() else None}
                 for lvl in ["High", "Medium", "Low"]}
        err = (~correct).astype(int)
        return {"risk_coverage": curve, "by_confidence_level": tiers,
                "abstain_rate": float(a["abstain"].mean()),
                "accuracy_answered": float(correct[~a["abstain"].values].mean()),
                "accuracy_abstained": float(correct[a["abstain"].values].mean()) if a["abstain"].any() else None,
                "auroc_std_predicts_error": safe_auc(err, a["model_std"].values),
                "reason_counts": a["confidence_reasons"].str.split("; ").explode().replace("", "none")
                .value_counts().to_dict()}
