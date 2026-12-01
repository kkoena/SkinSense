"""Extra catalogues (e.g. Indian brands) scored by the trained model without retraining.

SkinSense's preference model is evaluated on products it never saw (cold-start), using only
ingredients, price, category and brand. So any product with an ingredient list can be scored.

Put one or more CSV files in data/extra/ with these columns:

    brand, product_name, category, price_inr, size, ingredients, [product_id], [country], [source_url]

* category: Cleansers | Moisturizers | Treatments | Sunscreen | Eye Care | Masks | Toners
* ingredients: the INCI list exactly as printed on the pack, comma-separated, in order
* price_inr: MRP in rupees; size like "30 ml" or "50 g"

The engine loads these files at start-up, builds the same features as training, predicts preference
match for every skin type, and adds the products to picks, dupes, routines and the knowledge graph.
Products have no reviews, so their confidence says "No reviews yet (prediction from ingredients only)".
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .data_prep import ingredient_groups, load_function_groups, parse_inci, position_weight
from .formulation import parse_size_ml
from .suitability import skin_onehot

EXTRA_DIR = C.ROOT / "data" / "extra"
REQUIRED = ["brand", "product_name", "category", "price_inr", "ingredients"]
CATEGORY_ALIASES = {"cleanser": "Cleansers", "face wash": "Cleansers", "moisturiser": "Moisturizers",
                    "moisturizer": "Moisturizers", "cream": "Moisturizers", "serum": "Treatments",
                    "treatment": "Treatments", "sunscreen": "Sunscreen", "spf": "Sunscreen",
                    "eye": "Eye Care", "mask": "Masks", "toner": "Toners"}
ACTIVE_GROUPS = {"aha", "bha", "pha", "retinoid", "vitamin_c", "benzoyl_peroxide", "azelaic_acid",
                 "niacinamide", "sulfur"}


def _norm_category(c: str) -> str:
    c = str(c).strip()
    if c in ("Cleansers", "Moisturizers", "Treatments", "Sunscreen", "Eye Care", "Masks", "Toners"):
        return c
    low = c.lower()
    return next((v for k, v in CATEGORY_ALIASES.items() if k in low), c.title())


SKIPPED: list[str] = []


def load_extra(paths=None) -> pd.DataFrame:
    """Load every valid catalogue CSV; files without the required columns are skipped (listed in SKIPPED)."""
    paths = paths if paths is not None else sorted(EXTRA_DIR.glob("*.csv"))
    frames = []
    SKIPPED.clear()
    for p in paths:
        try:
            df = pd.read_csv(p, encoding_errors="replace")
        except Exception as ex:
            SKIPPED.append(f"{Path(p).name}: {type(ex).__name__}")
            continue
        df.columns = [c.strip().lower() for c in df.columns]
        missing = [c for c in REQUIRED if c not in df]
        if missing:
            SKIPPED.append(f"{Path(p).name}: missing columns {missing}")
            continue
        obf = C.LOOKUPS / "obf_ingredients.csv"
        if obf.exists() and "product_id" in df:  # full lists found on Open Beauty Facts replace key-ingredient lists
            full = pd.read_csv(obf).drop_duplicates("product_id").set_index("product_id")["ingredients"]
            hit = df["product_id"].astype(str).isin(full.index)
            df.loc[hit, "ingredients"] = df.loc[hit, "product_id"].astype(str).map(full)
            if "ingredients_note" in df:
                df.loc[hit, "ingredients_note"] = None
        if "ingredients_note" in df:              # listed products whose ingredients are unknown stay (unscored)
            unknown = df["ingredients_note"].astype(str).str.contains("not listed", na=False)
            df.loc[unknown, "ingredients"] = df.loc[unknown, "ingredients"].fillna("")
        df = df.dropna(subset=["product_name", "ingredients"])
        df["source_file"] = Path(p).name
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if "product_id" not in df or df["product_id"].isna().any():
        slug = (df["brand"].astype(str) + "-" + df["product_name"].astype(str)).str.lower() \
            .map(lambda s: re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:48])
        df["product_id"] = df.get("product_id", pd.Series(index=df.index, dtype=object)).fillna("IN-" + slug)
    df["country"] = df.get("country", pd.Series("India", index=df.index)).fillna("India")
    df["category"] = df["category"].map(_norm_category)
    df["price_inr"] = pd.to_numeric(df["price_inr"], errors="coerce")
    df = df.dropna(subset=["price_inr"]).drop_duplicates("product_id")
    return df.set_index("product_id")


def build_features(extra: pd.DataFrame, engine) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Products table + feature matrix in exactly the training layout."""
    rules = load_function_groups()
    ex = engine._explain_data
    pf_cols = list(engine.product_features.columns)
    ing_cols = ex.ingredient_cols
    grp_cols = ex.group_cols
    base = engine.products
    cat_maps = {}
    for col in ["brand_name", "secondary_category", "tertiary_category"]:
        cats = pd.Index(sorted(base[col].fillna("unknown").astype(str).unique())) if col in base else pd.Index([])
        cat_maps[col] = {c: i for i, c in enumerate(cats)}

    prods, feats = [], []
    for pid, r in extra.iterrows():
        inci = parse_inci(str(r["ingredients"]))
        grp = dict.fromkeys(grp_cols, 0.0)
        ing = dict.fromkeys(ing_cols, 0.0)
        for rank, name in enumerate(inci, start=1):
            w = position_weight(rank)
            col = f"ing__{name}"
            if col in ing:
                ing[col] = w
            groups = ex.ingredient_to_groups.get(name)
            if groups is None:
                groups = ingredient_groups(name, rules)
                ex.ingredient_to_groups[name] = groups
            for g in groups:
                key = f"fg__{g}"
                if key in grp:
                    grp[key] = max(grp[key], w)
        n_act = sum(1 for g, v in grp.items() if v > 0 and g[4:] in ACTIVE_GROUPS)
        price = float(r["price_inr"])
        row = {"log_price_inr": np.log1p(price), "n_ingredients": len(inci), "n_actives": n_act,
               "cat__brand_name": cat_maps["brand_name"].get(str(r["brand"]), -1),
               "cat__secondary_category": cat_maps["secondary_category"].get(r["category"], -1),
               "cat__tertiary_category": -1, **grp, **ing}
        feats.append(pd.Series(row, name=pid))
        size = r.get("size") if "size" in r else None
        size_ml = parse_size_ml(str(size)) if isinstance(size, str) else np.nan
        prods.append(pd.Series({
            "product_name": str(r["product_name"]), "brand_name": str(r["brand"]), "price_inr": price,
            "secondary_category": r["category"], "tertiary_category": "unknown", "inci": inci,
            "size": size if isinstance(size, str) else None, "size_ml": size_ml,
            "price_per_10ml_inr": round(price / size_ml * 10, 1) if size_ml and size_ml == size_ml else np.nan,
            "country": r.get("country", "India"), "is_extra": True,
            "source_url": r.get("source_url") if "source_url" in r else None,
            "made_for": r.get("made_for") if isinstance(r.get("made_for"), str) else None,
            "listed_concern": r.get("listed_concern") if isinstance(r.get("listed_concern"), str) else None,
            "ingredients_note": r.get("ingredients_note") if isinstance(r.get("ingredients_note"), str) else None},
            name=pid))
    feat_df = pd.DataFrame(feats).reindex(columns=pf_cols, fill_value=0.0).astype(np.float32)
    return pd.DataFrame(prods), feat_df


def suitability_rows(engine, feat_df: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    sm = engine.model
    rows = []
    known = set(c[5:] for c in engine._explain_data.ingredient_cols) | \
        {i for i, g in engine._explain_data.ingredient_to_groups.items() if g}
    for st in C.SKIN_TYPES:
        r = pd.DataFrame({"skin_type": st}, index=feat_df.index)
        X = pd.concat([skin_onehot(r["skin_type"]), feat_df], axis=1).reindex(
            columns=sm.feature_cols, fill_value=0.0).astype(np.float32)
        p = sm.proba(X)
        dist = sm.ood_distance(X)
        for pid, pi, di in zip(feat_df.index, p, dist):
            inci = products.loc[pid, "inci"]
            mapping = float(np.mean([i in known for i in inci])) if len(inci) else 0.0
            reasons = ["No reviews yet (prediction from ingredients only)"]
            if mapping < 0.6:
                reasons.append("Ingredient list incompletely mapped")
            if di > sm.ood_threshold:
                reasons.append("Formulation differs from the training data")
            low = di > sm.ood_threshold or mapping < 0.4
            rows.append({"product_id": pid, "skin_type": st, "p_suitable": float(pi), "model_std": np.nan,
                         "ood_distance": float(di), "n_reviews": 0, "ingredient_mapping": mapping,
                         "confidence_score": 0.35 if low else 0.55,
                         "confidence": "Low" if low else "Medium",
                         "confidence_reasons": "; ".join(reasons), "abstain": bool(low),
                         "abstain_reason": "; ".join(reasons) if low else ""})
    return pd.DataFrame(rows)


def extend_engine(engine, extra: pd.DataFrame) -> int:
    """Add extra products to a loaded engine (in memory). Returns the number of products added."""
    extra = extra[~extra.index.isin(engine.products.index)]
    if extra.empty:
        return 0
    prods, feats = build_features(extra, engine)
    for col in engine.products.columns:
        if col not in prods:
            prods[col] = np.nan
    if "country" not in engine.products:
        engine.products["country"] = np.nan
        engine.products["is_extra"] = False
    engine.products = pd.concat([engine.products, prods[list(dict.fromkeys(list(engine.products.columns) +
                                                                          list(prods.columns)))]])
    engine.product_features = pd.concat([engine.product_features, feats])
    engine.suitability = pd.concat([engine.suitability, suitability_rows(engine, feats, prods)], ignore_index=True)

    # recommender: rebuild content similarity over the full catalogue, keep learned co-likes
    from .recommender import DupeRecommender
    old = engine.recommender
    ex = engine._explain_data
    rec = DupeRecommender(engine.product_features, engine.products, ex.group_cols + ex.ingredient_cols, weights=old.w)
    n_old = len(old.ids)
    rec.colike[:n_old, :n_old] = old.colike
    rec.popularity[:n_old] = old.popularity
    rec.pop_norm[:n_old] = old.pop_norm
    engine.recommender = rec

    # knowledge graph
    if engine.kg is not None:
        G = engine.kg.G
        for pid, r in prods.iterrows():
            G.add_node(f"P:{pid}", type="product", label=r["product_name"], brand=r["brand_name"],
                       price_inr=float(r["price_inr"]), country=r.get("country"))
            G.add_node(f"C:{r['secondary_category']}", type="category", label=r["secondary_category"])
            G.add_edge(f"P:{pid}", f"C:{r['secondary_category']}", rel="BELONGS_TO_CATEGORY")
            for rank, ing in enumerate(r["inci"], start=1):
                if f"I:{ing}" not in G:
                    G.add_node(f"I:{ing}", type="ingredient", label=ing)
                    for g in ex.ingredient_to_groups.get(ing, ()):
                        G.add_node(f"F:{g}", type="function", label=g)
                        G.add_edge(f"I:{ing}", f"F:{g}", rel="HAS_FUNCTION")
                G.add_edge(f"P:{pid}", f"I:{ing}", rel="CONTAINS", position=rank, weight=position_weight(rank))
    return len(prods)
