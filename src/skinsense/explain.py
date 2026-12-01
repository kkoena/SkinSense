"""M3 - Explainability, ablation and counterfactuals.

* Counterfactual "what-if" per function group (model-agnostic, always available).
* Average counterfactual effect of each function group by skin type (answers RQ2).
* SHAP (TreeExplainer) when the `shap` package is installed.
* Ablation over feature families (answers RQ1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data_prep import SkinData
from .metrics import safe_auc
from .suitability import SuitabilityModel, build_matrix, make_gbm

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False


_GROUP_COL_CACHE: dict[int, dict[str, list[str]]] = {}


def group_columns(d: SkinData, group: str) -> list[str]:
    """Feature columns that carry a function group: its score and its member ingredients (cached)."""
    cache = _GROUP_COL_CACHE.get(id(d))
    if cache is None:
        cache = {}
        for c in d.ingredient_cols:
            for g in d.ingredient_to_groups.get(c[5:], ()):
                cache.setdefault(g, []).append(c)
        _GROUP_COL_CACHE[id(d)] = cache
    return [f"fg__{group}"] + cache.get(group, [])


def remove_group(X: pd.DataFrame, d: SkinData, group: str) -> pd.DataFrame:
    X2 = X.copy()
    cols = [c for c in group_columns(d, group) if c in X2.columns]
    X2[cols] = 0.0
    return X2


def counterfactuals(sm: SuitabilityModel, d: SkinData, X_row: pd.DataFrame,
                    top: int = 5) -> list[dict]:
    """For one (product, skin type) row: how would suitability change without each group?"""
    groups = [c[4:] for c in d.group_cols if X_row[c].iloc[0] > 0]
    if not groups:
        return []
    batch = pd.concat([X_row] + [remove_group(X_row, d, g) for g in groups], ignore_index=True)
    p = sm.proba(batch)                     # one model call for the base row + every what-if
    base = float(p[0])
    out = [{"group": g, "without_group": float(pw), "effect_of_group": base - float(pw)}
           for g, pw in zip(groups, p[1:])]
    out.sort(key=lambda r: abs(r["effect_of_group"]), reverse=True)
    return out[:top]


def group_effects_by_skin(sm: SuitabilityModel, d: SkinData, X: pd.DataFrame,
                          skin: pd.Series, max_rows: int = 4000, seed: int = C.SEED) -> pd.DataFrame:
    """Average counterfactual effect (pp) of each function group, per skin type.
    Positive = the group raises predicted suitability for that skin type."""
    rng = np.random.default_rng(seed)
    rows = []
    for st in C.SKIN_TYPES:
        idx = skin.index[skin == st]
        if len(idx) > max_rows:
            idx = rng.choice(idx, max_rows, replace=False)
        Xs = X.loc[idx]
        base = sm.proba(Xs)
        for g in [c[4:] for c in d.group_cols]:
            has = Xs[f"fg__{g}"].values > 0
            if has.sum() < 30:
                continue
            p = sm.proba(remove_group(Xs[has], d, g))
            rows.append({"skin_type": st, "group": g, "n_rows": int(has.sum()),
                         "effect_pp": float((base[has] - p).mean() * 100)})
    return pd.DataFrame(rows).pivot(index="group", columns="skin_type", values="effect_pp") \
        if rows else pd.DataFrame()


def shap_summary(sm: SuitabilityModel, X: pd.DataFrame, max_rows: int = 3000,
                 seed: int = C.SEED) -> pd.DataFrame | None:
    """Mean |SHAP| per feature. LightGBM: native TreeSHAP via pred_contrib (robust to ingredient
    names with quotes/backslashes, which break LightGBM's JSON model dump used by the shap package).
    Other models: the shap package if installed. Never raises: explanations are optional."""
    Xs = X.sample(min(max_rows, len(X)), random_state=seed)[sm.feature_cols]
    try:
        if hasattr(sm.model, "booster_"):                       # LightGBM
            sv = np.asarray(sm.model.booster_.predict(Xs.values, pred_contrib=True))[:, :-1]
        elif HAS_SHAP:
            sv = shap.TreeExplainer(sm.model).shap_values(Xs)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
        else:
            return None
    except Exception as ex:                                     # pragma: no cover
        print(f"   SHAP skipped: {type(ex).__name__}: {ex}")
        return None
    return (pd.DataFrame({"feature": sm.feature_cols, "mean_abs_shap": np.abs(sv).mean(0)})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))


def ablation(d: SkinData, splits: dict, seed: int = C.SEED) -> pd.DataFrame:
    X = build_matrix(d)
    y = d.reviews["is_recommended"].values
    skin = [c for c in X if c.startswith("skin__")]
    price_brand_cat = ["log_price_inr"] + [c for c in X if c.startswith("cat__")]
    families = {
        "skin type only": skin,
        "price + brand + category": skin + price_brand_cat,
        "function groups only": skin + d.group_cols + ["n_actives"],
        "ingredients only (groups + INCI)": skin + d.group_cols + d.ingredient_cols +
                                            ["n_ingredients", "n_actives"],
        "all features": list(X.columns),
    }
    tr, te = splits["train"], splits["test"]
    rows = []
    for name, cols in families.items():
        m = make_gbm(seed).fit(X.loc[tr, cols], y[tr])
        rows.append({"features": name, "n_features": len(cols),
                     "test_auroc": safe_auc(y[te], m.predict_proba(X.loc[te, cols])[:, 1])})
    return pd.DataFrame(rows)
