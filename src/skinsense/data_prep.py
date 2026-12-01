"""M1 - Data preparation & feature engineering.

Loads the Kaggle "Sephora Products and Skincare Reviews" files, filters skincare,
removes leaky columns, flags incentivized reviews, parses INCI ingredient lists,
maps ingredients to function groups and builds position-weighted features.
"""
from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

# ----------------------------------------------------------------------------- loading

def load_raw(data_dir: Path | str = C.DATA_RAW) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (products, reviews) exactly as in the Kaggle files."""
    data_dir = Path(data_dir)
    products = pd.read_csv(data_dir / "product_info.csv")
    extra = sorted(data_dir.glob("product_info_*.csv"))        # e.g. product_info_nykaa.csv (import-nykaa)
    if extra:
        products = pd.concat([products] + [pd.read_csv(f, low_memory=False) for f in extra], ignore_index=True)
    review_files = sorted(data_dir.glob("reviews_*.csv"))
    if not review_files:
        raise FileNotFoundError(f"No reviews_*.csv files found in {data_dir}")
    reviews = pd.concat(
        (pd.read_csv(f, low_memory=False) for f in review_files), ignore_index=True
    )
    reviews = reviews.loc[:, ~reviews.columns.str.startswith("Unnamed")]
    return products, reviews


# ----------------------------------------------------------------------------- INCI parsing

_PCT = re.compile(r"\d+(\.\d+)?\s*%")
_SPLIT = re.compile(r",(?![^()]*\))")          # split on commas not inside parentheses


def _to_text(raw) -> str:
    if not isinstance(raw, str) or not raw.strip():
        return ""
    try:
        parts = ast.literal_eval(raw)
        if isinstance(parts, (list, tuple)):
            # drop variant headers such as "Mini size:" and marketing lines
            parts = [p for p in parts if isinstance(p, str) and not p.strip().endswith(":")]
            return ", ".join(parts)
    except (ValueError, SyntaxError):
        pass
    return raw


def parse_inci(raw) -> list[str]:
    """Parse an ingredient field into an ordered list of normalized INCI names."""
    text = _to_text(raw).lower()
    text = re.split(r"may contain|\+/-|please be aware", text)[0]
    out, seen = [], set()
    for tok in _SPLIT.split(text):
        tok = _PCT.sub("", tok)
        tok = re.sub(r"[*•\.\[\]\"']", " ", tok)
        tok = re.sub(r"^\s*-+\s*", "", tok)
        tok = re.sub(r"\s+", " ", tok).strip(" -;:")
        if 2 <= len(tok) <= 80 and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def position_weight(rank: int) -> float:
    """Concentration proxy: INCI lists are ordered by concentration (above 1%)."""
    return 1.0 / np.sqrt(rank)


# ----------------------------------------------------------------------------- function groups

def load_function_groups(path: Path | str = C.LOOKUPS / "function_groups.csv"):
    df = pd.read_csv(path)
    return [(re.compile(p), g) for p, g in zip(df["pattern"], df["function_group"])]


def ingredient_groups(name: str, rules) -> set[str]:
    return {g for rx, g in rules if rx.search(name)}


# ----------------------------------------------------------------------------- dataset

@dataclass
class SkinData:
    products: pd.DataFrame                 # one row per product (clean, with parsed INCI)
    product_features: pd.DataFrame         # numeric features indexed by product_id
    reviews: pd.DataFrame                  # modelling reviews
    ingredient_cols: list[str] = field(default_factory=list)
    group_cols: list[str] = field(default_factory=list)
    meta_cols: list[str] = field(default_factory=list)
    ingredient_to_groups: dict = field(default_factory=dict)
    interactions: pd.DataFrame | None = None   # all (author, product, liked) pairs, unsampled


def flag_incentivized(text: pd.Series) -> pd.Series:
    rx = re.compile("|".join(C.INCENTIVIZED_PATTERNS), re.I)
    return text.fillna("").str.contains(rx)


def prepare(products: pd.DataFrame, reviews: pd.DataFrame,
            sample: int | None = C.REVIEW_SAMPLE, drop_incentivized: bool = True,
            seed: int = C.SEED) -> SkinData:
    rules = load_function_groups()

    # ---- products
    p = products.copy()
    if "primary_category" in p:
        p = p[p["primary_category"].fillna("").str.lower() == "skincare"]
    p = p.drop(columns=[c for c in C.LEAKY_COLUMNS if c in p.columns])
    p["inci"] = p["ingredients"].apply(parse_inci)
    # Nykaa products carry only the key ingredients named in the title (sometimes none), so they are all kept
    extra_src = p["source"].fillna("").ne("") if "source" in p else pd.Series(False, index=p.index)
    p = p[(p["inci"].str.len() >= 3) | extra_src].copy()
    p["price_inr"] = p["price_usd"].astype(float) * C.USD_TO_INR
    for col in ["brand_name", "secondary_category", "tertiary_category"]:
        p[col] = p.get(col, pd.Series("unknown", index=p.index)).fillna("unknown")
    p = p.drop_duplicates("product_id").set_index("product_id")

    # ---- ingredient vocabulary
    freq = Counter(i for lst in p["inci"] for i in lst)
    vocab = [i for i, n in freq.most_common() if n >= C.MIN_INGREDIENT_PRODUCTS][: C.TOP_INGREDIENTS]
    all_ings = set(freq)
    ing2grp = {i: ingredient_groups(i, rules) for i in all_ings}
    groups = sorted({g for _, g in rules})

    ing_rows, grp_rows = [], []
    for pid, lst in p["inci"].items():
        ing_w, grp_w = {}, dict.fromkeys(groups, 0.0)
        for rank, ing in enumerate(lst, start=1):
            w = position_weight(rank)
            ing_w[ing] = w
            for g in ing2grp.get(ing, ()):
                grp_w[g] = max(grp_w[g], w)
        ing_rows.append({f"ing__{i}": ing_w.get(i, 0.0) for i in vocab})
        grp_rows.append({f"fg__{g}": v for g, v in grp_w.items()})

    ing_df = pd.DataFrame(ing_rows, index=p.index)
    grp_df = pd.DataFrame(grp_rows, index=p.index)
    meta = pd.DataFrame(index=p.index)
    meta["log_price_inr"] = np.log1p(p["price_inr"])
    meta["n_ingredients"] = p["inci"].str.len()
    meta["n_actives"] = (grp_df[[c for c in grp_df if c.split("__")[1] in
                                 {"aha", "bha", "pha", "retinoid", "vitamin_c", "benzoyl_peroxide",
                                  "azelaic_acid", "niacinamide", "sulfur"}]] > 0).sum(axis=1)
    for col in ["brand_name", "secondary_category", "tertiary_category"]:
        meta[f"cat__{col}"] = p[col].astype("category").cat.codes
    feats = pd.concat([meta, grp_df, ing_df], axis=1)

    # ---- reviews
    r = reviews.copy()
    r = r[r["product_id"].isin(p.index)]
    r = r[r["is_recommended"].notna() & r["skin_type"].isin(C.SKIN_TYPES)]
    text = r.get("review_text", pd.Series("", index=r.index)).fillna("") + " " + \
        r.get("review_title", pd.Series("", index=r.index)).fillna("")
    r["text"] = text.str.strip()
    r["incentivized"] = flag_incentivized(r["text"])
    if drop_incentivized:
        r = r[~r["incentivized"]]
    r = r.drop(columns=[c for c in C.LEAKY_COLUMNS if c in r.columns])
    r["is_recommended"] = r["is_recommended"].astype(int)
    keep = [c for c in ["author_id", "product_id", "is_recommended", "submission_time"] if c in r]
    interactions = r[keep].copy()
    if sample and len(r) > sample:
        # keep every review from the added sources (Nykaa); sample only Sephora
        extra = r["source"].fillna("").ne("") if "source" in r else pd.Series(False, index=r.index)
        n_main = max(sample - int(extra.sum()), 0)
        main = r[~extra]
        r = pd.concat([main.sample(min(n_main, len(main)), random_state=seed), r[extra]])
    r = r.reset_index(drop=True)

    return SkinData(
        products=p, product_features=feats, reviews=r,
        ingredient_cols=list(ing_df.columns), group_cols=list(grp_df.columns),
        meta_cols=list(meta.columns), ingredient_to_groups=ing2grp,
        interactions=interactions,
    )


def data_card(d: SkinData, raw_products: pd.DataFrame, raw_reviews: pd.DataFrame) -> dict:
    r = d.reviews
    return {
        "raw_products": int(len(raw_products)),
        "raw_reviews": int(len(raw_reviews)),
        "skincare_products_with_ingredients": int(len(d.products)),
        "modelling_reviews": int(len(r)),
        "recommend_rate": round(float(r["is_recommended"].mean()), 4),
        "skin_type_counts": r["skin_type"].value_counts().to_dict(),
        "skin_tone_missing_pct": round(float(r.get("skin_tone", pd.Series(dtype=str)).isna().mean() * 100), 2),
        "n_ingredient_features": len(d.ingredient_cols),
        "n_function_groups": len(d.group_cols),
        "leaky_columns_removed": C.LEAKY_COLUMNS,
    }
