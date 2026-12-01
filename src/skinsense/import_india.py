"""Convert Kaggle Indian e-commerce datasets into SkinSense's extra catalogue.

    python run.py import-india --ecom data/raw_india/ecommerce_cosmetics.csv \
                               --nykaa "data/raw_india/nyka_popular_brands_products_2022_10_16.csv"

1. E-commerce Cosmetic Products (Kaggle: devi5723/e-commerce-cosmetics-dataset)
   -> keeps Indian marketplaces (Amazon.in / Flipkart), skincare only, rows with an ingredient list
   -> writes data/extra/india.csv (scored by the model from ingredients, no retraining)
2. Nykaa - Popular Brands (Kaggle: jithinanievarghese/nykaa-popular-brands-cosmetics-beauty-products)
   -> no ingredients, so it can't be scored; it is matched by brand + name to the products above to add
      Nykaa MRP, rating and image URL -> data/lookups/product_images.csv

Column names are detected automatically (case-insensitive); run with --show to print them.
"""
from __future__ import annotations

import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

INDIAN_SITES = ("amazon", "flipkart", "nykaa", "myntra", "purplle", "tira", "ajio")
MAKEUP_WORDS = r"foundation|concealer|\bprimer|\bcompact\b|blush|highlighter|bronzer|kajal|kohl|eyeliner|mascara|" \
               r"lipstick|lip gloss|lip liner|eyeshadow|eye shadow|palette|\bnail|setting spray|bb cream|cc cream|" \
               r"contour|shampoo|conditioner|\bhair|perfume|deodorant|body wash|\bsoap\b|razor|toothpaste|" \
               r"pencil|\bliner\b|liner gel|lip ?colou?r|\blips?tick|\bbrow|matte ink|kiss proof|finishing mist|" \
               r"setting mist|fragrance mist|body mist|hand gel|sanitiz|kajal|sindoor|crayon|\s-\s\d{2,3}\s*$"
CATEGORY_RULES = [
    ("Sunscreen", r"sunscreen|sun screen|spf|sun block|sunblock|uv protect"),
    ("Eye Care", r"eye cream|eye gel|under eye|under-eye|eye serum|dark circle"),
    ("Masks", r"mask|face pack|peel[- ]off|clay|ubtan pack"),
    ("Toners", r"toner|mist|astringent|essence"),
    ("Cleansers", r"face wash|facewash|cleanser|cleansing|micellar|scrub|exfoliat"),
    ("Treatments", r"serum|ampoule|booster|spot|acne gel|treatment|oil\b|face oil|retinol|niacinamide"),
    ("Moisturizers", r"moisturi[sz]|cream|lotion|gel|balm|emulsion|day cream|night cream"),
]


SEPARATORS = r"[,;|\u2022\u00b7\n]"
EMPTY = {"nan", "none", "", "na", "n/a", "not available", "-", "null", "[]"}


def _read(path) -> pd.DataFrame:
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, low_memory=False, encoding_errors="replace")


def _norm_brand(b) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(b).lower().replace("&", "and"))


def _n_ingredients(v) -> int:
    t = str(v).strip()
    if t.lower() in EMPTY or len(t) < 8:
        return 0
    return len([x for x in re.split(SEPARATORS, t) if x.strip()])


def _find(df: pd.DataFrame, *keys: str, exclude: tuple = ()) -> str | None:
    cols = {c: c.lower().replace("_", " ").strip() for c in df.columns}
    for k in keys:
        for c, low in cols.items():
            if k in low and not any(x in low for x in exclude):
                return c
    return None


def _price(v) -> float:
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    m = re.findall(r"\d[\d,]*\.?\d*", str(v))
    return float(m[0].replace(",", "")) if m else np.nan


def _key(brand: str, name: str) -> str:
    s = f"{brand} {name}".lower()
    s = re.sub(r"\(.*?\)|\b\d+(\.\d+)?\s*(ml|g|gm|gms|grams|mg|oz|l)\b", " ", s)
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


def _slug(brand: str, name: str) -> str:
    return "IN-" + re.sub(r"[^a-z0-9]+", "-", f"{brand}-{name}".lower()).strip("-")[:48]


def _category(text: str) -> str | None:
    t = str(text).lower()
    if re.search(MAKEUP_WORDS, t):
        return None
    return next((cat for cat, rx in CATEGORY_RULES if re.search(rx, t)), None)


def _size(name: str) -> str | None:
    m = re.search(r"(\d+(\.\d+)?)\s*(ml|g|gm|gms|grams)\b", str(name).lower())
    return f"{m.group(1)} {'ml' if m.group(3) == 'ml' else 'g'}" if m else None


def diagnose(df: pd.DataFrame, cols: dict) -> None:
    """Printed with --show so a 0-product result can be explained from one run."""
    ing = df[cols["ingredients"]] if cols["ingredients"] else pd.Series(dtype=str)
    has = ing.map(_n_ingredients) >= 2
    for key in ("website", "country", "category"):
        if cols.get(key):
            g = pd.DataFrame({"v": df[cols[key]].fillna("").astype(str).str.strip(), "has": has})
            t = g.groupby("v")["has"].agg(["size", "mean"]).sort_values("size", ascending=False).head(10)
            print(f"  {key}: " + ", ".join(f"{v} ({int(n):,}, {m:.0%} with ingredients)" for v, (n, m) in t.iterrows()))
    sample = ing[has].fillna("").astype(str).head(2).str.slice(0, 120).tolist()
    print("  ingredient sample:", sample or "none found")


def convert_ecom(path: str | Path, min_ingredients: int = 4, show: bool = False,
                 india_brands: set | None = None) -> tuple[pd.DataFrame, dict]:
    df = _read(path)
    cols = {
        "name": _find(df, "product name", "product_name", "name", "title", exclude=("href", "url")),
        "website": _find(df, "website", "site", "source", "platform"),
        "country": _find(df, "country"),
        "brand": _find(df, "brand"),
        "category": _find(df, "category", exclude=("sub",)),
        "subcategory": _find(df, "subcategory", "sub category", "sub_category"),
        "type": _find(df, "type", "form"),
        "price": _find(df, "price", "mrp", "cost", exclude=("discount", "%")),
        "ingredients": _find(df, "ingredient"),
        "image": _find(df, "image", "img"),
        "rating": _find(df, "rating", exclude=("count", "number", "noof")),
        "url": _find(df, "href", "url", "link", exclude=("image", "img")),
    }
    stats = {"rows": int(len(df)), "columns_detected": cols}
    if show:
        print("Columns:", list(df.columns)); print("Detected:", cols); diagnose(df, cols)
    if not cols["name"] or not cols["ingredients"]:
        raise ValueError(f"Could not find product-name / ingredients columns in {list(df.columns)}")
    d = df.copy()
    site = d[cols["website"]].fillna("").astype(str).str.lower() if cols["website"] else pd.Series("", index=d.index)
    country = d[cols["country"]].fillna("").astype(str).str.lower() if cols["country"] else pd.Series("", index=d.index)
    brand = (d[cols["brand"]].fillna("").astype(str) if cols["brand"] else d[cols["name"]].fillna("").astype(str).str.split().str[0])
    d["_brand"] = brand.str.strip()
    # Indian market = sold on an Indian site, listed for India, or a brand Nykaa sells (price then comes from Nykaa)
    d["_indian_site"] = site.str.contains("|".join(INDIAN_SITES)) | country.str.contains("india")
    d["_nykaa_brand"] = d["_brand"].map(_norm_brand).isin(india_brands or set())
    stats["indian_site_rows"] = int(d["_indian_site"].sum())
    stats["nykaa_brand_rows"] = int((~d["_indian_site"] & d["_nykaa_brand"]).sum())
    d = d[d["_indian_site"] | d["_nykaa_brand"]]
    text = d[cols["name"]].fillna("").astype(str)
    for k in ("type", "subcategory", "category"):
        if cols[k]:
            text = d[cols[k]].fillna("").astype(str) + " " + text
    d = d.assign(_cat=text.map(_category)).dropna(subset=["_cat"])
    stats["skincare_rows"] = int(len(d))
    d = d[d[cols["ingredients"]].map(_n_ingredients) >= min_ingredients]
    stats["with_ingredients"] = int(len(d))
    out = pd.DataFrame({
        "brand": d["_brand"].str.title().replace({"Nan": "Unknown"}),
        "product_name": d[cols["name"]].fillna("").astype(str).str.strip().str.slice(0, 120),
        "category": d["_cat"],
        "price_inr": d[cols["price"]].map(_price) if cols["price"] else np.nan,
        "size": d[cols["name"]].map(_size),
        "ingredients": d[cols["ingredients"]].fillna("").astype(str).str.replace(r"\s*[;|\u2022\u00b7\n]+\s*", ", ", regex=True),
        "country": "India",
        "source_url": d[cols["url"]] if cols["url"] else None,
        "image_url": d[cols["image"]] if cols["image"] else None,
        "rating": pd.to_numeric(d[cols["rating"]], errors="coerce") if cols["rating"] else np.nan,
        "source_site": d[cols["website"]] if cols["website"] else None,
        "_indian_site": d["_indian_site"],
    })
    # Prices from non-Indian sites are in another currency: keep them only until Nykaa supplies an INR price
    out.loc[~out["_indian_site"], "price_inr"] = np.nan
    # "Plum Green Tea Face Wash" under brand Plum -> "Green Tea Face Wash" (the app shows "Brand - Name")
    out["product_name"] = [n[len(b):].lstrip(" -\u2013:|") if n.lower().startswith(b.lower() + " ") else n
                           for b, n in zip(out["brand"], out["product_name"])]
    out["_key"] = [_key(b, n) for b, n in zip(out["brand"], out["product_name"])]
    out = out.sort_values(["_indian_site", "rating"], ascending=False).drop_duplicates("_key")
    out["product_id"] = [_slug(b, n) for b, n in zip(out["brand"], out["product_name"])]
    out = out.drop_duplicates("product_id")
    stats["candidates"] = int(len(out))
    return out, stats


def finalize(out: pd.DataFrame, stats: dict) -> pd.DataFrame:
    out = out.dropna(subset=["price_inr"])
    out = out[(out["price_inr"] > 20) & (out["price_inr"] < 20000)].drop(columns=["_indian_site"])
    stats["products_written"] = int(len(out))
    stats["by_category"] = out["category"].value_counts().to_dict()
    stats["top_brands"] = out["brand"].value_counts().head(12).to_dict()
    return out


def nykaa_brands(path) -> set:
    nk = _read(path)
    b = _find(nk, "brand")
    return set(nk[b].map(_norm_brand)) - {"", "nan"} if b else set()


def match_nykaa(products: pd.DataFrame, path: str | Path, threshold: float = 0.72, show: bool = False):
    nk = _read(path)
    cols = {"name": _find(nk, "product title", "product name", "title", "name",
                          exclude=("brand", "url", "listing", "href")),
            "brand": _find(nk, "brand"),
            "mrp": _find(nk, "mrp", "original price"),
            "price": _find(nk, "price", exclude=("mrp", "original")),
            "rating": _find(nk, "rating", exclude=("count", "total", "number")),
            "url": _find(nk, "product url", "url", exclude=("image", "listing")),
            "image": _find(nk, "image", "img")}
    if show:
        print("Nykaa columns:", list(nk.columns)); print("Detected:", cols)
    if not cols["name"]:
        raise ValueError(f"Could not find a product-name column in {list(nk.columns)}")
    nk_brand = nk[cols["brand"]].fillna("").astype(str) if cols["brand"] else pd.Series("", index=nk.index)
    # Nykaa titles usually start with the brand: "Minimalist 10% Niacinamide Face Serum (30ml)"
    nk["_key"] = [_key(b, re.sub(rf"^{re.escape(b)}\s*", "", str(n), flags=re.I)) for b, n in zip(nk_brand, nk[cols["name"]])]
    nk["_brand"] = nk_brand.map(_norm_brand)
    by_brand = {b: g for b, g in nk.groupby("_brand")} if cols["brand"] else {"": nk}
    matches = []
    for pid, r in products.set_index("product_id").iterrows():
        pool = by_brand.get(_norm_brand(r["brand"]))
        if pool is None or pool.empty:
            continue
        scores = pool["_key"].map(lambda k: SequenceMatcher(None, k, r["_key"]).ratio())
        j = scores.idxmax()
        if scores[j] >= threshold:
            m = pool.loc[j]
            matches.append({"product_id": pid, "nykaa_name": m[cols["name"]], "score": round(float(scores[j]), 3),
                            "nykaa_mrp": _price(m[cols["mrp"]]) if cols["mrp"] else np.nan,
                            "nykaa_price": _price(m[cols["price"]]) if cols["price"] else np.nan,
                            "nykaa_rating": pd.to_numeric(m[cols["rating"]], errors="coerce") if cols["rating"] else np.nan,
                            "nykaa_url": m[cols["url"]] if cols["url"] else None,
                            "image_url": m[cols["image"]] if cols["image"] else None})
    return pd.DataFrame(matches), {"nykaa_rows": int(len(nk)), "columns_detected": cols, "matched": len(matches)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Import Indian skincare products into SkinSense")
    ap.add_argument("--ecom", required=True, help="E-commerce cosmetic dataset CSV (devi5723)")
    ap.add_argument("--nykaa", help="Nykaa popular brands CSV (jithinanievarghese), optional")
    ap.add_argument("--out", default=str(C.ROOT / "data" / "extra" / "india.csv"))
    ap.add_argument("--images", default=str(C.LOOKUPS / "product_images.csv"))
    ap.add_argument("--min-ingredients", type=int, default=4)
    ap.add_argument("--show", action="store_true", help="print detected columns")
    a = ap.parse_args(argv)

    brands = nykaa_brands(a.nykaa) if a.nykaa else set()
    prods, st = convert_ecom(a.ecom, a.min_ingredients, a.show, brands)
    print(f"E-commerce dataset: {st['rows']:,} rows -> {st['indian_site_rows']:,} on Indian sites "
          f"+ {st['nykaa_brand_rows']:,} more from brands Nykaa sells -> {st['skincare_rows']:,} skincare -> "
          f"{st['with_ingredients']:,} with ingredients -> {st['candidates']:,} unique")
    images = prods[["product_id", "image_url"]].dropna()
    images = images[images["image_url"].fillna("").astype(str).str.startswith("http")]
    if a.nykaa and len(prods):
        m, ms = match_nykaa(prods, a.nykaa, show=a.show)
        print(f"Nykaa dataset: {ms['nykaa_rows']:,} rows -> matched {ms['matched']:,} of our products "
              "(adds INR price, rating, photo)")
        if len(m):
            prods = prods.merge(m.drop(columns=["image_url"]), on="product_id", how="left")
            prods["price_inr"] = prods["nykaa_mrp"].fillna(prods["nykaa_price"]).fillna(prods["price_inr"])
            prods["source_url"] = prods["nykaa_url"].fillna(prods["source_url"]) if "nykaa_url" in prods else prods["source_url"]
            nk_img = m[["product_id", "image_url"]].dropna()
            nk_img = nk_img[nk_img["image_url"].fillna("").astype(str).str.startswith("http")]
            images = pd.concat([nk_img, images]).drop_duplicates("product_id")
    prods = finalize(prods, st)
    images = images[images["product_id"].isin(prods["product_id"])]
    print(f"Kept {st['products_written']:,} products with an INR price")
    print("  by category:", st["by_category"])
    print("  top brands:", st["top_brands"])
    if not len(prods):
        print("No products kept. Run again with --show and send the 'website / country / category' lines.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    keep = ["product_id", "brand", "product_name", "category", "price_inr", "size", "ingredients", "country",
            "source_url", "rating", "nykaa_rating"]
    prods[[c for c in keep if c in prods]].to_csv(a.out, index=False)
    print(f"Wrote {len(prods):,} products -> {a.out}")
    if len(images):
        img_path = Path(a.images)
        if img_path.exists():
            old = pd.read_csv(img_path)
            images = pd.concat([images, old]).drop_duplicates("product_id")
        images.to_csv(img_path, index=False)
        print(f"Wrote {len(images):,} image links -> {img_path}")
    print("Restart or refresh the app: the products appear with 'Indian brands only' in Get started.")


if __name__ == "__main__":
    main()
