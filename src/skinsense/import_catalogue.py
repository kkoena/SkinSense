"""More Indian, Korean and international products with real photos, prices, shop links and ingredient lists.

    python run.py import-catalogue --nykaa data/raw_india/nyka_popular_brands_products_2022_10_16.csv \
                                   --obf  data/raw_india/en.openbeautyfacts.org.products.csv.gz

1. Nykaa catalogue (the products file you already have, ~3,600 products): every face-skincare product that is not
   already in the trained model becomes a catalogue product with its Nykaa photo, MRP and Nykaa link. Brands are
   tagged Indian / Korean / International (brands.py). The model scores them from their ingredients.
2. Open Beauty Facts export (optional, free, CC BY-SA, https://world.openbeautyfacts.org/data):
   * full ingredient lists for products whose shop listing names only the key actives (Nykaa / Purplle),
     which also makes the cheaper-alternative finder work for them;
   * photos for products that have none (the Sephora catalogue has no images), matched by brand + name.
   Everything is matched offline in a few minutes; no web lookups.
Then run: python run.py fetch-images --from-links   (saves the photos locally)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .brands import origin_of
from .fetch_images import _brand_key, best_match
from .import_india import _find, _price, _read
from .import_nykaa import _skincare_category, key_ingredients

OUT = C.ROOT / "data" / "extra" / "nykaa_catalogue.csv"
IMAGES = C.LOOKUPS / "product_images.csv"
INGREDIENTS = C.LOOKUPS / "obf_ingredients.csv"


def nykaa_catalogue(path, trained_ids: set | None = None) -> tuple[pd.DataFrame, dict]:
    nk = _read(path)
    c = {"id": _find(nk, "product id"), "brand": _find(nk, "brand"),
         "title": _find(nk, "product title", "title", "name", exclude=("brand", "url", "listing")),
         "mrp": _find(nk, "mrp"), "price": _find(nk, "price", exclude=("mrp",)),
         "image": _find(nk, "image"), "url": _find(nk, "product url", exclude=("image", "listing")),
         "rating": _find(nk, "rating", exclude=("count",)), "tags": _find(nk, "tags"),
         "listing": _find(nk, "listing page name", "listing")}
    st = {"rows": int(len(nk))}
    nk = nk.drop_duplicates(c["id"]) if c["id"] else nk
    text = nk[c["title"]].fillna("").astype(str)
    for k in ("listing", "tags"):
        if c[k]:
            text = text + " " + nk[c[k]].fillna("").astype(str)
    nk = nk.assign(_cat=text.map(_skincare_category))
    nk = nk.dropna(subset=["_cat"])
    st["skincare"] = int(len(nk))
    ids = "NK" + nk[c["id"]].astype(str)
    if trained_ids:
        keep = ~ids.isin(trained_ids)
        st["already_in_model"] = int((~keep).sum())
        nk, ids = nk[keep], ids[keep]
    brand = nk[c["brand"]].fillna("").astype(str).str.strip()
    title = nk[c["title"]].fillna("").astype(str).str.strip()
    name = [t[len(b):].strip(" -:") if b and t.lower().startswith(b.lower()) else t for b, t in zip(brand, title)]
    mrp = nk[c["mrp"]].map(_price) if c["mrp"] else pd.Series(np.nan, index=nk.index)
    price = mrp.fillna(nk[c["price"]].map(_price)) if c["price"] else mrp
    inci = [key_ingredients(t) for t in title]
    out = pd.DataFrame({
        "product_id": "IN-NY-" + nk[c["id"]].astype(str).values,
        "brand": brand.values, "product_name": name, "category": nk["_cat"].values,
        "price_inr": price.values,
        "ingredients": [", ".join(x) for x in inci],
        "ingredients_note": ["key ingredients from product name" if x else "ingredients not listed" for x in inci],
        "country": [origin_of(b, True) for b in brand],
        "source_url": nk[c["url"]].values if c["url"] else None,
        "image_url": nk[c["image"]].astype(str).values if c["image"] else None,
        "shop_rating": pd.to_numeric(nk[c["rating"]], errors="coerce").values if c["rating"] else np.nan,
    })
    out = out[(out["price_inr"] > 20) & (out["price_inr"] < 20000)]
    st["products"] = int(len(out))
    st["by_origin"] = out["country"].value_counts().to_dict()
    return out, st


OBF_COLS = ["code", "product_name", "brands", "categories_en", "countries_en", "ingredients_text", "image_url",
            "image_front_url", "url"]


ALIASES = {
    "product_name": ["product_name", "product_name_en", "generic_name", "generic_name_en", "abbreviated_product_name"],
    "brands": ["brands", "brand", "brands_tags", "brand_owner", "brands_en"],
    "ingredients_text": ["ingredients_text", "ingredients_text_en", "ingredients_text_with_allergens"],
    "image_front_url": ["image_front_url", "image_url", "image_small_url", "image_front_small_url"],
    "categories_en": ["categories_en", "categories", "categories_tags"],
    "countries_en": ["countries_en", "countries", "countries_tags"],
    "code": ["code", "_id"], "url": ["url", "link"],
}


def _obf_header(path):
    """Detect separator and map the export's column names to the ones we use."""
    for sep in ("\t", ",", ";"):
        try:
            head = pd.read_csv(path, sep=sep, nrows=0, encoding_errors="replace")
        except Exception:
            continue
        cols = {str(c).strip().lstrip("\ufeff").lower(): c for c in head.columns}
        found = {}
        for want, alts in ALIASES.items():
            got = next((cols[a] for a in alts if a in cols), None)
            if got is not None:
                found[want] = got
        if "product_name" in found and "brands" in found:
            return sep, found
    raise ValueError(
        f"{path} does not look like the Open Beauty Facts product export (no product-name / brand columns). "
        f"First columns found: {list(head.columns)[:12] if 'head' in dir() else 'none'}. "
        "If the file is very small, the download failed: download it again.")


def read_obf(path, chunksize: int = 50_000) -> pd.DataFrame:
    """Open Beauty Facts CSV export (tab-separated, .csv or .csv.gz): products with a name, brand and either an
    ingredient list or a photo. Column names are matched flexibly (exports change over time)."""
    sep, cols = _obf_header(path)
    rename = {v: k for k, v in cols.items()}
    parts, total = [], 0
    for ch in pd.read_csv(path, sep=sep, usecols=list(cols.values()), dtype=str, chunksize=chunksize,
                          on_bad_lines="skip", encoding_errors="replace", low_memory=False, quoting=3 if sep == "\t" else 0):
        total += len(ch)
        ch = ch.rename(columns=rename).dropna(subset=["product_name", "brands"])
        ing = ch["ingredients_text"].fillna("") if "ingredients_text" in ch else pd.Series("", index=ch.index)
        img = ch["image_front_url"].fillna("") if "image_front_url" in ch else pd.Series("", index=ch.index)
        ok = ing.str.count(",").ge(3) | img.str.startswith("http")
        parts.append(ch[ok])
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(cols))
    for c in ("ingredients_text", "image_front_url"):
        if c not in df:
            df[c] = None
    df["brands"] = df["brands"].astype(str).str.replace(r"\ben:", "", regex=True)   # brands_tags look like "en:cosrx"
    df.attrs["rows_read"] = total
    return df


def obf_index(obf: pd.DataFrame) -> dict:
    idx: dict[str, list] = {}
    for r in obf.to_dict("records"):
        for b in str(r["brands"]).split(","):
            k = _brand_key(b)
            if k:
                idx.setdefault(k, []).append(r)
    return idx


def enrich(products: pd.DataFrame, idx: dict, need_ingredients: set, need_photo: set,
           threshold: float = 0.6) -> tuple[list, list]:
    """Match products (brand_name, product_name) to Open Beauty Facts; return ingredient rows and photo rows."""
    ing_rows, img_rows = [], []
    for pid, r in products.iterrows():
        pid = str(pid)
        if pid not in need_ingredients and pid not in need_photo:
            continue
        bk = _brand_key(r["brand_name"])
        pool = idx.get(bk) or [x for k, v in idx.items() if len(k) >= 4 and (k in bk or bk in k) for x in v][:400]
        if not pool:
            continue
        m = best_match(r["brand_name"], r["product_name"], pool, threshold)
        if not m:
            # best_match needs a photo; ingredient-only records are matched separately
            m = best_match(r["brand_name"], r["product_name"],
                           [{**x, "image_front_url": "none"} for x in pool], threshold)
            if m:
                m["image"] = None
        if not m:
            continue
        ing = str(m.get("ingredients_text") or "")
        if pid in need_ingredients and ing.count(",") >= 3:
            ing_rows.append({"product_id": pid, "ingredients": " ".join(ing.split()), "source": "Open Beauty Facts"})
        img = m.get("image")
        if pid in need_photo and isinstance(img, str) and img.startswith("http"):
            img_rows.append({"product_id": pid, "image_url": img})
    return ing_rows, img_rows


SHOP_LINKS = C.LOOKUPS / "shop_links.csv"


def shop_catalogue(path, store: str, existing: pd.DataFrame | None = None, threshold: float = 0.72):
    """Any shop's product export (Tira, Myntra, Amazon...): brand, name, price, image, link (+ ingredients).

    A product the app already has (same brand, very similar name) only gains this shop as an extra
    "where to buy" link with its price; the rest become new catalogue products."""
    import re
    from difflib import SequenceMatcher
    df = _read(path)
    df.columns = [re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", str(c)).lower() for c in df.columns]
    c = {"brand": _find(df, "brand"),
         "name": _find(df, "product name", "product title", "title", "name", exclude=("brand", "url", "image", "category")),
         "mrp": _find(df, "mrp", "original price", "list price", "regular price"),
         "price": _find(df, "price", exclude=("mrp", "discount", "original", "list", "regular", "%")),
         "image": _find(df, "image", "img", "photo", exclude=("alt", "count")),
         "url": _find(df, "product url", "url", "link", exclude=("image", "img")),
         "ingredients": _find(df, "ingredient"), "category": _find(df, "category", "type", exclude=("sub",))}
    if not c["name"]:
        raise ValueError(f"{path}: no product-name column in {list(df.columns)}")
    names = df[c["name"]].fillna("").astype(str).str.strip()
    brand = df[c["brand"]].fillna("").astype(str).str.strip() if c["brand"] else names.str.split().str[0]
    name = [n[len(b):].strip(" -:") if b and n.lower().startswith(b.lower()) else n for b, n in zip(brand, names)]
    text = names + " " + (df[c["category"]].fillna("").astype(str) if c["category"] else "")
    price = df[c["mrp"]].map(_price) if c["mrp"] else pd.Series(np.nan, index=df.index)
    if c["price"]:
        price = price.fillna(df[c["price"]].map(_price))
    out = pd.DataFrame({"brand": brand.values, "product_name": name, "category": text.map(_skincare_category).values,
                        "price_inr": price.values,
                        "image_url": df[c["image"]].astype(str).values if c["image"] else None,
                        "source_url": df[c["url"]].astype(str).values if c["url"] else None,
                        "ingredients": df[c["ingredients"]].fillna("").astype(str).values if c["ingredients"] else ""})
    out = out.dropna(subset=["category"])
    out = out[(out["price_inr"] > 20) & (out["price_inr"] < 50000)]
    st = {"rows": int(len(df)), "skincare_with_price": int(len(out))}
    # products we already have -> extra shop link
    links, new = [], []
    by_brand: dict = {}
    if existing is not None and len(existing):
        for pid, r in existing.iterrows():
            by_brand.setdefault(_brand_key(r["brand_name"]), []).append((str(pid), _clean_name(r["product_name"])))
    for r in out.itertuples():
        pool = by_brand.get(_brand_key(r.brand), [])
        nk = _clean_name(r.product_name)
        best = max(pool, key=lambda t: SequenceMatcher(None, nk, t[1]).ratio(), default=None)
        if best and SequenceMatcher(None, nk, best[1]).ratio() >= threshold:
            links.append({"product_id": best[0], "store": store, "url": r.source_url, "price_inr": r.price_inr})
        else:
            new.append(r)
    new = pd.DataFrame(new).drop(columns=["Index"], errors="ignore")
    if len(new):
        slug = (new["brand"] + "-" + new["product_name"]).str.lower().str.replace(r"[^a-z0-9]+", "-", regex=True)
        new["product_id"] = f"IN-{store[:2].upper()}-" + slug.str.strip("-").str.slice(0, 44)
        new = new.drop_duplicates("product_id")
        inci = [key_ingredients(n) for n in new["product_name"]]
        has_full = new["ingredients"].astype(str).str.count(",") >= 3
        new["ingredients"] = [i if f else ", ".join(k) for i, f, k in zip(new["ingredients"], has_full, inci)]
        new["ingredients_note"] = [None if f else ("key ingredients from product name" if k else "ingredients not listed")
                                   for f, k in zip(has_full, inci)]
        new["country"] = [origin_of(b, True) for b in new["brand"]]
    st.update(extra_links=len(links), new_products=int(len(new)))
    return new, pd.DataFrame(links), st


def _clean_name(s: str) -> str:
    from .fetch_images import _clean
    return _clean(s)


def _merge_csv(path: Path, rows: pd.DataFrame, key: str = "product_id"):
    if path.exists():
        rows = pd.concat([rows, pd.read_csv(path)]).drop_duplicates(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(path, index=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Nykaa catalogue + Open Beauty Facts enrichment")
    ap.add_argument("--nykaa", help="nyka_popular_brands_products_*.csv")
    ap.add_argument("--obf", help="Open Beauty Facts export: en.openbeautyfacts.org.products.csv(.gz)")
    ap.add_argument("--shop", help="any shop's product export CSV (brand, name, price, image, link)")
    ap.add_argument("--store", help="shop name for --shop, e.g. Tira")
    a = ap.parse_args(argv)
    if not (a.nykaa or a.obf or a.shop):
        ap.error("give --nykaa, --obf and/or --shop")
    if a.shop and not a.store:
        ap.error("--shop needs --store, e.g. --store Tira")
    trained = set()
    info = C.DATA_RAW / "product_info_nykaa.csv"
    if info.exists():
        trained = set(pd.read_csv(info)["product_id"].astype(str))
    if a.nykaa:
        cat, st = nykaa_catalogue(a.nykaa, trained)
        print(f"Nykaa catalogue: {st['rows']:,} rows -> {st['skincare']:,} face skincare -> "
              f"{st.get('already_in_model', 0):,} already in the model -> {st['products']:,} added  {st['by_origin']}")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        cat.drop(columns=["image_url"]).to_csv(OUT, index=False)
        img = cat[["product_id", "image_url"]]
        _merge_csv(IMAGES, img[img["image_url"].astype(str).str.startswith("http")])
        print(f"Wrote {OUT} and {int(img['image_url'].astype(str).str.startswith('http').sum()):,} photo links")
    if a.shop:
        from .engine import SkinSenseEngine, default_bundle
        e = SkinSenseEngine(default_bundle())
        new, links, st = shop_catalogue(a.shop, a.store, e.products)
        print(f"{a.store}: {st['rows']:,} rows -> {st['skincare_with_price']:,} face skincare with a price -> "
              f"{st['extra_links']:,} products we already had get a {a.store} link + price, "
              f"{st['new_products']:,} new products")
        if len(links):
            links = links.assign(store=a.store)
            if SHOP_LINKS.exists():
                old = pd.read_csv(SHOP_LINKS)
                links = pd.concat([links, old[~((old["store"] == a.store) & old["product_id"].isin(links["product_id"]))]])
            links.to_csv(SHOP_LINKS, index=False)
        if len(new):
            path = C.ROOT / "data" / "extra" / f"{a.store.lower()}_catalogue.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            new.drop(columns=["image_url"]).to_csv(path, index=False)
            img = new[["product_id", "image_url"]]
            _merge_csv(IMAGES, img[img["image_url"].astype(str).str.startswith("http")])
            print(f"Wrote {path}")
    if a.obf:
        print("Reading Open Beauty Facts export (a few minutes)...")
        obf = read_obf(a.obf)
        print(f"  {obf.attrs.get('rows_read', 0):,} rows read -> {len(obf):,} products with a name, brand and "
              "ingredients or photo")
        idx = obf_index(obf)
        from .engine import SkinSenseEngine, default_bundle
        e = SkinSenseEngine(default_bundle())
        p = e.products
        note = p["ingredients_note"].astype(str) if "ingredients_note" in p else pd.Series("", index=p.index)
        need_ing = set(p.index[note.str.contains("key ingredients|not listed", na=False)].astype(str))
        need_img = {str(i) for i in p.index if not e.has_photo(i)}
        print(f"  matching {len(need_ing):,} products needing full ingredient lists and {len(need_img):,} needing photos")
        ing_rows, img_rows = enrich(p, idx, need_ing, need_img)
        if ing_rows:
            _merge_csv(INGREDIENTS, pd.DataFrame(ing_rows))
        if img_rows:
            _merge_csv(IMAGES, pd.DataFrame(img_rows))
            src = pd.DataFrame([{"product_id": r["product_id"], "source": "Open Beauty Facts", "license": "CC BY-SA",
                                 "page": "", "image_url": r["image_url"], "match_score": None} for r in img_rows])
            _merge_csv(C.LOOKUPS / "image_sources.csv", src)
        print(f"  found {len(ing_rows):,} full ingredient lists and {len(img_rows):,} photos")
    print("Next: python run.py fetch-images --from-links   (saves photos locally), then restart the app.")
    if a.obf:
        print("For Nykaa products in the trained model to use the full lists: re-run import-nykaa, then train.")


if __name__ == "__main__":
    main()
