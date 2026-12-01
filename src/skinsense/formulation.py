"""Formulation comparison and price/value intelligence.

* compare_formulations: added / removed ingredients, Jaccard and position-weighted similarity,
  function-group differences. Differences do NOT establish that a product is better, worse or safer.
* parse_size_ml / value table: cost per 10 mL and price percentile within category.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .data_prep import position_weight

ML_PER_OZ = 29.5735


def parse_size_ml(size) -> float:
    if not isinstance(size, str):
        return np.nan
    s = size.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(ml|g)\b", s)
    if m:
        return float(m.group(1))
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:fl\.?\s*)?oz", s)
    return float(m.group(1)) * ML_PER_OZ if m else np.nan


def value_table(products: pd.DataFrame) -> pd.DataFrame:
    v = pd.DataFrame(index=products.index)
    v["size_ml"] = products.get("size", pd.Series(index=products.index, dtype=object)).apply(parse_size_ml)
    v["price_per_10ml_inr"] = (products["price_inr"] / v["size_ml"] * 10).round(1)
    cat = products["secondary_category"]
    v["category_price_pct"] = products.groupby(cat)["price_inr"].rank(pct=True).round(3)
    v["category_per_ml_pct"] = v.groupby(cat)["price_per_10ml_inr"].rank(pct=True).round(3)
    return v


def compare_formulations(inci_a: list[str], inci_b: list[str], ing2grp: dict | None = None,
                         top: int = 10) -> dict:
    a, b = list(inci_a), list(inci_b)
    sa, sb = set(a), set(b)
    wa = {i: position_weight(k) for k, i in enumerate(a, 1)}
    wb = {i: position_weight(k) for k, i in enumerate(b, 1)}
    allk = sa | sb
    wj = sum(min(wa.get(i, 0), wb.get(i, 0)) for i in allk) / max(sum(max(wa.get(i, 0), wb.get(i, 0)) for i in allk), 1e-9)
    out = {"jaccard": round(len(sa & sb) / max(len(allk), 1), 3), "weighted_similarity": round(float(wj), 3),
           "only_in_first": [i for i in a if i not in sb][:top], "only_in_second": [i for i in b if i not in sa][:top],
           "position_changes": [{"ingredient": i, "first": a.index(i) + 1, "second": b.index(i) + 1}
                                for i in a[:top] if i in sb and abs(a.index(i) - b.index(i)) >= 3],
           "note": "Formulation differences do not establish that a product is better, worse or safer."}
    if ing2grp is not None:
        ga = {g for i in a for g in ing2grp.get(i, ())}
        gb = {g for i in b for g in ing2grp.get(i, ())}
        out.update(functions_only_in_first=sorted(ga - gb), functions_only_in_second=sorted(gb - ga),
                   shared_functions=sorted(ga & gb))
    return out
