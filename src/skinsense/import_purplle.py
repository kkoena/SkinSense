"""Add the Kaggle "Indian skincare dataset" (arushin4/indian-skincare-dataset, Purplle products).

    python run.py import-purplle --file "data/raw_india/Skinpro - Skinpro (2).csv" \
                                 --nykaa data/raw_india/nyka_popular_brands_products_2022_10_16.csv --show

Each row is a product with the skin types it is listed for ("Dry,Oily,Normal"), a concern ("Acne"),
a Purplle link and a product photo link. The columns are found by name and, if the names are unusual,
by content (purplle.com links, image links, lists of skin types), so the exact header does not matter.

* ingredients: the ingredients column if there is one, else key ingredients named in the product name
* price:       the price column if there is one, else the matching Nykaa product's MRP (--nykaa);
               products with no price anywhere are left out
* photos:      the image links go to data/lookups/product_images.csv
* output:      data/extra/purplle.csv, picked up by the app automatically (no retraining). The model
               scores these products from their ingredients; the listed skin types are kept as
               "made_for" and used to check the model (agreement report at the end).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .import_india import _find, _key, _norm_brand, _price, _read, match_nykaa
from .import_nykaa import _skincare_category, key_ingredients

SKIN_WORDS = {"dry": "dry", "oily": "oily", "normal": "normal", "combination": "combination", "combo": "combination",
              "sensitive": "sensitive", "all": "all"}
INDIAN_BRANDS = [
    "Foxtale", "Minimalist", "Plum", "Mamaearth", "Dot & Key", "Dot and Key", "The Derma Co", "Deconstruct", "Re'equil",
    "Reequil", "Pilgrim", "WOW Skin Science", "WOW", "Biotique", "Himalaya", "Lakme", "Pond's", "Ponds", "Cetaphil",
    "Neutrogena", "DERMDOC", "Dermdoc", "Good Vibes", "Alps Goodness", "Bella Vita", "mCaffeine", "Mcaffeine",
    "Aqualogica", "Simple", "Garnier", "L'Oreal Paris", "L'Oreal", "Nivea", "Kama Ayurveda", "Forest Essentials",
    "Just Herbs", "Lotus Herbals", "Lotus", "VLCC", "Joy", "Khadi Natural", "Khadi", "Earth Rhythm", "Dr. Sheth's",
    "Dr Sheth's", "Dr. Sheths", "The Conscious Chemist", "Conscious Chemist", "Fixderma", "Sebamed", "Bioderma",
    "La Roche-Posay", "Innisfree", "COSRX", "Cosrx", "Neemli Naturals", "Neemli", "Chemist at Play", "Suganda",
    "Quench Botanics", "Quench", "Hyphen", "Swiss Beauty", "Lacto Calamine", "Clean & Clear", "Clinic Plus",
    "St. Botanica", "St.Botanica", "Arata", "Juicy Chemistry", "Brillare", "Sanfe", "Pond's", "Olay", "Vaseline",
    "Cerave", "CeraVe", "The Ordinary", "Klairs", "Some By Mi", "Beauty of Joseon", "Isntree", "Derma Co",
    "Skinkraft", "Bare Anatomy", "Be Bodywise", "Man Matters", "Beardo", "Ustraa", "Bombay Shaving Company",
    "Kaya", "Lotus Professional", "Coco Soul", "Organic Harvest", "Soulflower", "Iba", "Blue Heaven", "Insight",
    "Faces Canada", "Sugar", "Lakme 9to5", "Hydra", "Cipla", "Acne-UV", "Physiogel", "Eucerin", "Avene",
]


def _content_col(df: pd.DataFrame, test, exclude=()) -> str | None:
    """First column whose non-empty values mostly pass `test` (for files with unusual headers)."""
    for c in df.columns:
        if c in exclude:
            continue
        v = df[c].dropna().astype(str).head(200)
        if len(v) and v.map(test).mean() > 0.6:
            return c
    return None


def _is_skin_list(v: str) -> bool:
    parts = [x.strip().lower() for x in re.split(r"[,/|;&]| and ", v) if x.strip()]
    return bool(parts) and all(any(w in x for w in SKIN_WORDS) for x in parts) and len(v) < 80


def parse_skin_types(v) -> list[str]:
    t = str(v).lower()
    if not t or t == "nan":
        return []
    found = []
    for w, st in SKIN_WORDS.items():
        if re.search(rf"\b{w}\b", t) and st not in found:
            found.append(st)
    if "all" in found:
        return ["dry", "oily", "normal", "combination", "sensitive"]
    return found


def split_brand(name: str, known: list[str]) -> tuple[str, str]:
    """'Foxtale One Zit Wonder Gel' -> ('Foxtale', 'One Zit Wonder Gel'), longest known brand first."""
    n = str(name).strip()
    low = _norm_brand(n)
    for b in sorted(known, key=lambda x: -len(_norm_brand(x))):
        nb = _norm_brand(b)
        if nb and low.startswith(nb):
            # shortest prefix of the original name that normalises to the brand ("Dot & Key" = "dotandkey")
            cut = next((i for i in range(1, len(n) + 1) if _norm_brand(n[:i]) == nb), 0)
            return b, n[cut:].lstrip(" -:|'s").strip() or n
    first = n.split()[0] if n.split() else n
    return first, n[len(first):].strip() or n


def convert(path, nykaa_path=None, show: bool = False):
    df = _read(path)
    # drop pandas' saved index columns ("Unnamed: 0" holding 0, 1, 2, ...), not real data without a header
    idx_cols = [c for c in df.columns if str(c).startswith("Unnamed")
                and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.95]
    df = df.drop(columns=idx_cols)
    cols = {
        "name": _find(df, "product name", "product_name", "name", "product", "title",
                      exclude=("url", "link", "image", "img", "id", "type", "skin", "concern", "unnamed")),
        "brand": _find(df, "brand"),
        "skin": _find(df, "skin type", "skin_type", "skintype", "skin"),
        "concern": _find(df, "concern", "problem", "issue", "target"),
        "url": _find(df, "product url", "product link", "url", "link", exclude=("image", "img", "photo")),
        "image": _find(df, "image", "img", "photo", "picture"),
        "price": _find(df, "price", "mrp", "cost", exclude=("discount", "%")),
        "ingredients": _find(df, "ingredient"),
        "category": _find(df, "category", "product type", exclude=("skin",)),
    }
    used = set(v for v in cols.values() if v)
    if not cols["url"]:
        cols["url"] = _content_col(df, lambda v: "purplle.com" in v or ("http" in v and "/product" in v), used)
    if not cols["image"]:
        cols["image"] = _content_col(df, lambda v: bool(re.search(r"ppl-media|\.(jpe?g|png|webp)", v, re.I)),
                                     used | {cols["url"]})
    if not cols["skin"]:
        cols["skin"] = _content_col(df, _is_skin_list, used)
    used = set(v for v in cols.values() if v)
    if not cols["name"]:
        text = [c for c in df.columns if c not in used and not pd.api.types.is_numeric_dtype(df[c])]
        cols["name"] = max(text, key=lambda c: df[c].astype(str).str.len().median()) if text else None
    if show:
        print("Columns:", list(df.columns)); print("Detected:", cols)
        print(df.head(3).T.to_string()[:1500])
    if not cols["name"]:
        raise ValueError(f"Could not find the product-name column in {list(df.columns)}")
    st = {"rows": int(len(df))}

    known = list(INDIAN_BRANDS)
    if nykaa_path:
        nk = _read(nykaa_path)
        b = _find(nk, "brand")
        if b:
            known += nk[b].dropna().astype(str).unique().tolist()
    names = df[cols["name"]].fillna("").astype(str).str.strip()
    if cols["brand"]:
        brand = df[cols["brand"]].fillna("").astype(str).str.strip()
        pname = [re.sub(rf"^{re.escape(b)}\s*", "", n, flags=re.I) if b else n for b, n in zip(brand, names)]
    else:
        split = [split_brand(n, known) for n in names]
        brand, pname = pd.Series([b for b, _ in split], index=df.index), [p for _, p in split]
    concern = df[cols["concern"]].fillna("").astype(str) if cols["concern"] else pd.Series("", index=df.index)
    cat_text = names + " " + (df[cols["category"]].fillna("").astype(str) if cols["category"] else "")
    out = pd.DataFrame({
        "brand": brand.values,
        "product_name": pname,
        "category": cat_text.map(_skincare_category).values,
        "price_inr": df[cols["price"]].map(_price).values if cols["price"] else np.nan,
        "made_for": [", ".join(parse_skin_types(v)) for v in df[cols["skin"]]] if cols["skin"] else None,
        "listed_concern": concern.str.strip().values,
        "source_url": df[cols["url"]].values if cols["url"] else None,
        "image_url": df[cols["image"]].astype(str).values
        if cols["image"] else None,
    })
    if cols["ingredients"]:
        out["ingredients"] = df[cols["ingredients"]].fillna("").astype(str).values
        out["ingredients_note"] = None
        thin = out["ingredients"].str.count(",") < 2
    else:
        thin = pd.Series(True, index=out.index)
    # no (or a very short) ingredient list: use key ingredients named in the product name / concern
    out.loc[thin, "ingredients"] = [", ".join(key_ingredients(n + " " + c)) for n, c in
                                    zip(names[thin.values], concern[thin.values])]
    out.loc[thin, "ingredients_note"] = "key ingredients from product name"
    st["skincare"] = int(out["category"].notna().sum())
    out = out.dropna(subset=["category"])
    no_ing = out["ingredients"].str.len() == 0
    out.loc[no_ing, "ingredients_note"] = "ingredients not listed"
    st["with_ingredients"] = int((~no_ing).sum())
    out["product_id"] = ("IN-PU-" + (out["brand"] + "-" + out["product_name"]).str.lower()
                         .str.replace(r"[^a-z0-9]+", "-", regex=True).str.strip("-").str.slice(0, 44))
    out = out.drop_duplicates("product_id")

    st["nykaa_prices"] = 0
    if nykaa_path and out["price_inr"].isna().any():
        q = out.assign(_key=[_key(b, n) for b, n in zip(out["brand"], out["product_name"])])
        m, _ = match_nykaa(q, nykaa_path, threshold=0.6)
        if len(m):
            m = m.set_index("product_id")
            fill = out["product_id"].map(m["nykaa_mrp"].fillna(m["nykaa_price"]))
            st["nykaa_prices"] = int((out["price_inr"].isna() & fill.notna()).sum())
            out["price_inr"] = out["price_inr"].fillna(fill)
            if "image_url" in m:
                img = out["product_id"].map(m["image_url"])
                out["image_url"] = out["image_url"].where(out["image_url"].astype(str).str.startswith("http"), img)
    st["no_price"] = int(out["price_inr"].isna().sum())
    out = out.dropna(subset=["price_inr"])
    out = out[(out["price_inr"] > 20) & (out["price_inr"] < 20000)]
    out["country"] = "India"
    st["products_written"] = int(len(out))
    st["with_photo"] = int(out["image_url"].astype(str).str.startswith("http").sum()) if "image_url" in out else 0
    st["by_category"] = out["category"].value_counts().to_dict()
    st["top_brands"] = out["brand"].value_counts().head(10).to_dict()
    return out, st


def agreement(extra_ids: list[str]) -> dict | None:
    """How often the model's top skin types match the skin types the product is listed for."""
    from sklearn.metrics import roc_auc_score
    from .engine import SkinSenseEngine, default_bundle
    e = SkinSenseEngine(default_bundle())
    rows = []
    for pid in extra_ids:
        if pid not in e.products.index:
            continue
        listed = set(str(e.products.loc[pid].get("made_for") or "").replace(" ", "").split(",")) - {""}
        listed &= set(C.SKIN_TYPES)
        if not listed or listed == set(C.SKIN_TYPES):          # "all skin types" says nothing
            continue
        for stype in C.SKIN_TYPES:
            p = e.suit(pid, stype)[0]
            if p == p:
                rows.append((int(stype in listed), p))
    if len(rows) < 20 or len({y for y, _ in rows}) < 2:
        return None
    y, p = zip(*rows)
    return {"pairs": len(rows), "auroc": round(float(roc_auc_score(y, p)), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Add the Kaggle Indian skincare dataset (Purplle products)")
    ap.add_argument("--file", required=True)
    ap.add_argument("--nykaa", help="Nykaa products CSV: fills missing prices and brand names")
    ap.add_argument("--out", default=str(C.ROOT / "data" / "extra" / "purplle.csv"))
    ap.add_argument("--images", default=str(C.LOOKUPS / "product_images.csv"))
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args(argv)
    out, st = convert(a.file, a.nykaa, a.show)
    print(f"Indian skincare dataset: {st['rows']:,} rows -> {st['skincare']:,} face skincare -> "
          f"{st['with_ingredients']:,} with known ingredients -> {st['products_written']:,} with a price "
          f"({st['nykaa_prices']:,} prices from Nykaa, {st['no_price']:,} left out without a price)")
    print(f"  photos: {st['with_photo']:,}   by category: {st['by_category']}")
    print("  (products without known ingredients are shown with their photo and listed skin types, but the "
          "model says 'not enough information' for them)")
    print(f"  top brands: {st['top_brands']}")
    if not len(out):
        print("No products kept. Run again with --show and paste the output.")
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    keep = ["product_id", "brand", "product_name", "category", "price_inr", "ingredients", "ingredients_note",
            "made_for", "listed_concern", "country", "source_url"]
    out[keep].to_csv(a.out, index=False)
    print(f"Wrote {len(out):,} products -> {a.out}")
    if "image_url" in out:
        img = out[["product_id", "image_url"]]
        img = img[img["image_url"].astype(str).str.startswith("http")]
        path = Path(a.images)
        if path.exists():
            img = pd.concat([img, pd.read_csv(path)]).drop_duplicates("product_id")
        img.to_csv(path, index=False)
        print(f"Wrote photo links -> {path}")
    try:
        ag = agreement(out["product_id"].tolist())
        if ag:
            print(f"Check: model vs listed skin types on {ag['pairs']:,} product-skin pairs: AUROC {ag['auroc']} "
                  "(0.5 = no agreement, 1.0 = perfect)")
    except Exception as ex:
        print(f"(agreement check skipped: {type(ex).__name__}: {ex})")
    print("Restart the app: the products appear under 'Indian brands only'.")


if __name__ == "__main__":
    main()
