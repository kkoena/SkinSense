"""Add Nykaa reviews (Indian buyers, Indian-market brands) to the Sephora training data.

    python run.py import-nykaa --reviews data/raw_india/nyka_top_brands_cosmetics_product_reviews.csv \
                               --products data/raw_india/nyka_popular_brands_products_2022_10_16.csv
    python run.py train

Kaggle: jithinanievarghese/cosmetics-and-beauty-products-reviews-top-brands (+ the companion products file).

The Nykaa data has no skin-type column and no ingredient lists, so:
  * skin type is extracted from the review text ("I have oily skin", "my skin is dry", "combination skin here")
  * liked = 4-5 stars (Sephora's is_recommended), not liked = 1-3 stars
  * ingredients = key ingredients named in the product title / tags ("10% Niacinamide Serum",
    "Vitamin C Face Wash"), so they are partial lists; the confidence engine reports this
Writes two files in Sephora's format next to the Sephora data, which `train` picks up automatically:
  data/raw/product_info_nykaa.csv and data/raw/reviews_nykaa.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .import_india import MAKEUP_WORDS, _category, _find, _norm_brand, _price, _read

NOT_FACE = r"\bbody\b|hand cream|foot|\blip\b|lip balm|\bhair\b|scalp|shampoo|baby|intimate|underarm|deo|" \
           r"talc|powder\b|kit\b|combo|gift|set of|pack of \d|trimmer|massager|roller|brush|sponge|tissue|wipes"

# key ingredients that Indian product titles name -> INCI names the function-group rules understand
KEY_INGREDIENTS = [
    (r"vitamin\s*c|vit\s*c|ascorbic", "ascorbic acid"),
    (r"niacinamide|vitamin\s*b3", "niacinamide"),
    (r"hyaluronic", "sodium hyaluronate"),
    (r"salicylic|\bbha\b", "salicylic acid"),
    (r"glycolic", "glycolic acid"),
    (r"lactic", "lactic acid"),
    (r"mandelic", "mandelic acid"),
    (r"\baha\b", "glycolic acid"),
    (r"\bpha\b|gluconolactone", "gluconolactone"),
    (r"retinol|retinoid", "retinol"),
    (r"retinal\b", "retinal"),
    (r"bakuchiol", "bakuchiol"),
    (r"ceramide", "ceramide np"),
    (r"peptide", "palmitoyl tripeptide-1"),
    (r"squalane", "squalane"),
    (r"panthenol|vitamin\s*b5|pro-?vitamin b5", "panthenol"),
    (r"\burea\b", "urea"),
    (r"vitamin\s*e\b|tocopherol|vitamin\s*c\s*(?:\+|&|and)\s*e\b", "tocopherol"),
    (r"ferulic", "ferulic acid"),
    (r"alpha[- ]?arbutin|\barbutin\b", "alpha-arbutin"),
    (r"kojic", "kojic acid"),
    (r"tranexamic", "tranexamic acid"),
    (r"licorice|liquorice|mulethi", "glycyrrhiza glabra root extract"),
    (r"azelaic", "azelaic acid"),
    (r"benzoyl", "benzoyl peroxide"),
    (r"sulphur|sulfur", "sulfur"),
    (r"\bzinc\b(?! oxide)", "zinc pca"),
    (r"zinc oxide|mineral sunscreen|physical sunscreen", "zinc oxide"),
    (r"centella|\bcica\b|gotu kola", "centella asiatica extract"),
    (r"aloe", "aloe barbadensis leaf juice"),
    (r"tea tree", "melaleuca alternifolia leaf oil"),
    (r"green tea", "camellia sinensis leaf extract"),
    (r"\boat|colloidal", "avena sativa kernel extract"),
    (r"allantoin", "allantoin"),
    (r"shea", "butyrospermum parkii butter"),
    (r"cocoa", "theobroma cacao seed butter"),
    (r"coconut", "cocos nucifera oil"),
    (r"jojoba", "simmondsia chinensis seed oil"),
    (r"glycerin", "glycerin"),
    (r"turmeric|haldi|ubtan", "curcuma longa root extract"),
    (r"saffron|kesar|kumkumadi", "crocus sativus flower extract"),
    (r"neem", "azadirachta indica leaf extract"),
    (r"rose\b|rosewater|rose water|gulab", "rosa damascena flower water"),
    (r"sandal", "santalum album wood extract"),
    (r"rice", "oryza sativa extract"),
    (r"charcoal", "charcoal powder"),
    (r"clay|kaolin|multani|fuller", "kaolin"),
    (r"coffee", "coffea arabica seed extract"),
    (r"honey", "honey"),
    (r"papaya", "papain"),
    (r"lemon", "citrus limon fruit extract"),
    (r"orange", "citrus sinensis peel extract"),
    (r"cucumber", "cucumis sativus fruit extract"),
    (r"almond|badam", "prunus amygdalus dulcis oil"),
    (r"snail", "snail secretion filtrate"),
    (r"lavender", "lavandula angustifolia oil"),
    (r"peppermint|\bmint\b", "mentha piperita oil"),
    (r"eucalyptus", "eucalyptus globulus leaf oil"),
    (r"fragrance[- ]free|unscented", None),   # stated absence: recorded, not added
]

TERTIARY = {
    "Cleansers": "Face Wash & Cleansers", "Moisturizers": "Moisturizers", "Treatments": "Face Serums",
    "Sunscreen": "Face Sunscreen", "Toners": "Toners", "Masks": "Face Masks", "Eye Care": "Eye Creams & Treatments",
}

_ADJ = r"(?:very |extremely |super |really |slightly |a bit |quite |normal to |dry to |oily to |sensitive |acne[- ]prone |dehydrated )*"
_TYPE = r"(oily|dry|combination|combo|normal)"
SKIN_PATTERNS = [
    re.compile(rf"\b(?:i have|i've got|i got|i've|having|i am having|i'm having|with)\s+(?:an?\s+)?{_ADJ}{_TYPE}(?:[ -]to[ -]\w+)?\s+(?:and \w+ )?skin"),
    re.compile(rf"\bmy\s+{_ADJ}{_TYPE}(?:[ -]to[ -]\w+)?\s+(?:and \w+ )?skin"),
    re.compile(rf"\bmy (?:skin|skin type|face) is\s+(?:\w+ )?{_ADJ}{_TYPE}"),
    re.compile(rf"\b(?:for|on) (?:my|someone with|people with)\s+{_ADJ}{_TYPE}\s+skin"),
    re.compile(rf"\b{_TYPE}[ -]skinned\b"),
    re.compile(rf"\bas (?:an?|someone with)\s+{_ADJ}{_TYPE}[ -]skin"),
    re.compile(rf"\b{_TYPE} skin (?:girl|person|here|people like me)\b"),
]
LOOSE = re.compile(rf"\b(?:for|on)\s+{_ADJ}{_TYPE}\s+skin")      # "great for oily skin": weaker evidence


def _nid(v) -> str:
    """Nykaa product id as text: 123, 123.0 and "123" must all give "NK123" in both files."""
    t = str(v).strip()
    t = re.sub(r"\.0+$", "", t)
    return "NK" + t if t and t.lower() != "nan" else ""


def skin_type_from_text(text: str, loose: bool = False) -> str | None:
    t = " " + str(text).lower().replace("’", "'") + " "
    found = []
    for rx in SKIN_PATTERNS + ([LOOSE] if loose else []):
        found += [m.group(1) for m in rx.finditer(t)]
    found = {"combination" if f == "combo" else f for f in found}
    if not found:
        return None
    if len(found) == 1:
        return found.pop()
    if found <= {"oily", "dry", "combination"} and {"oily", "dry"} <= found:
        return "combination"          # "oily T-zone and dry cheeks"
    if "combination" in found:
        return "combination"
    return None                        # conflicting statements: leave unlabelled


def key_ingredients(text: str) -> list[str]:
    t = str(text).lower()
    out = []
    for rx, inci in KEY_INGREDIENTS:
        if inci and re.search(rx, t) and inci not in out:
            out.append(inci)
    return out


def _skincare_category(text: str) -> str | None:
    t = str(text).lower()
    if re.search(NOT_FACE, t):
        return None
    return _category(t)


def convert(reviews_path, products_path=None, loose: bool = False, show: bool = False):
    rv = _read(reviews_path)
    cols = {
        "pid": _find(rv, "product id"), "brand": _find(rv, "brand"),
        "title": _find(rv, "product title", "product name", exclude=("url",)),
        "text": _find(rv, "review text", "text", exclude=("title",)),
        "rtitle": _find(rv, "review title"), "rating": _find(rv, "review rating"),
        "author": _find(rv, "author"), "rid": _find(rv, "review id"), "date": _find(rv, "review date", "date"),
        "mrp": _find(rv, "mrp"), "price": _find(rv, "price", exclude=("mrp",)),
        "tags": _find(rv, "product tags", "tags"), "url": _find(rv, "product url", "url"),
        "prating": _find(rv, "product rating", exclude=("count",)),
        "buyer": _find(rv, "is a buyer", "buyer"),
    }
    if show:
        print("Review columns:", list(rv.columns)); print("Detected:", cols)
    for k in ("pid", "title", "text", "rating"):
        if not cols[k]:
            raise ValueError(f"Could not find the {k} column in {list(rv.columns)}")
    st = {"reviews": int(len(rv)), "products": int(rv[cols["pid"]].nunique())}

    # ---- products (one row per Nykaa product id)
    g = rv.groupby(cols["pid"], sort=False)
    prod = g.first()
    prod["_text"] = prod[cols["title"]].fillna("").astype(str) + " " + (prod[cols["tags"]].fillna("").astype(str) if cols["tags"] else "")
    prod["secondary_category"] = prod[cols["title"]].fillna("").astype(str).map(_skincare_category)
    if show:
        print("  sample titles:", prod[cols["title"]].fillna("").astype(str).head(5).tolist())
    prod = prod.dropna(subset=["secondary_category"])
    st["skincare_products"] = int(len(prod))
    prod["_inci"] = prod["_text"].map(key_ingredients)
    # keep products whose title names no ingredient too: their reviews still teach the model (category, price,
    # brand, skin type); the confidence engine marks their ingredient information as incomplete
    st["products_with_key_ingredients"] = int((prod["_inci"].str.len() >= 1).sum())
    mrp = prod[cols["mrp"]].map(_price) if cols["mrp"] else np.nan
    price = prod[cols["price"]].map(_price) if cols["price"] else np.nan
    price_inr = pd.Series(mrp, index=prod.index).fillna(pd.Series(price, index=prod.index))
    brand = prod[cols["brand"]].fillna("").astype(str).str.strip() if cols["brand"] else prod[cols["title"]].str.split().str[0]
    name = [re.sub(rf"^{re.escape(b)}\s*", "", str(t), flags=re.I).strip() or str(t)
            for b, t in zip(brand, prod[cols["title"]])]
    pinfo = pd.DataFrame({
        "product_id": [_nid(i) for i in prod.index],
        "product_name": name,
        "brand_name": brand.values,
        "price_usd": (price_inr / C.USD_TO_INR).round(2).values,
        "ingredients": [", ".join(x) if x else "" for x in prod["_inci"]],
        "primary_category": "Skincare",
        "secondary_category": prod["secondary_category"].values,
        "tertiary_category": prod["secondary_category"].map(TERTIARY).values,
        "rating": pd.to_numeric(prod[cols["prating"]], errors="coerce").values if cols["prating"] else np.nan,
        "country": "India",
        "source": "nykaa",
        "ingredients_note": ["key ingredients from product title" if x else "ingredients not listed"
                             for x in prod["_inci"]],
        "source_url": prod[cols["url"]].values if cols["url"] else None,
    }).dropna(subset=["price_usd"])
    pinfo = pinfo[pinfo["price_usd"] > 0]
    obf = C.LOOKUPS / "obf_ingredients.csv"
    if obf.exists():                       # full ingredient lists found by fetch-images replace title keywords
        full = pd.read_csv(obf).drop_duplicates("product_id").set_index("product_id")["ingredients"]
        hit = pinfo["product_id"].isin(full.index)
        pinfo.loc[hit, "ingredients"] = pinfo.loc[hit, "product_id"].map(full)
        pinfo.loc[hit, "ingredients_note"] = "full list from Open Beauty Facts"
        st["full_ingredient_lists"] = int(hit.sum())

    # ---- reviews with a skin type stated in the text
    r = rv[rv[cols["pid"]].isin(prod.index)].copy()
    st["skincare_reviews"] = int(len(r))
    text = r[cols["text"]].fillna("").astype(str)
    if cols["rtitle"]:
        text = r[cols["rtitle"]].fillna("").astype(str) + ". " + text
    r["skin_type"] = text.map(lambda t: skin_type_from_text(t, loose))
    r = r.dropna(subset=["skin_type"])
    rating = pd.to_numeric(r[cols["rating"]], errors="coerce")
    r = r[rating.notna()]
    rating = rating.loc[r.index]
    anon = r[cols["author"]].fillna("").astype(str).str.lower().isin(["", "anonymous", "nan"]) if cols["author"] \
        else pd.Series(True, index=r.index)
    rid = r[cols["rid"]].fillna("").astype(str) if cols["rid"] else pd.Series(r.index.astype(str), index=r.index)
    author = np.where(anon, "nk_r" + rid, "nk_" + r[cols["author"]].fillna("").astype(str).str.lower().str.replace(r"\W+", "_", regex=True)) \
        if cols["author"] else "nk_r" + rid
    reviews = pd.DataFrame({
        "author_id": author,
        "rating": rating.astype(int),
        "is_recommended": (rating >= 4).astype(float),
        "submission_time": pd.to_datetime(r[cols["date"]], errors="coerce").dt.strftime("%Y-%m-%d") if cols["date"] else None,
        "review_text": r[cols["text"]].fillna("").astype(str),
        "review_title": r[cols["rtitle"]].fillna("").astype(str) if cols["rtitle"] else "",
        "skin_type": r["skin_type"],
        "product_id": r[cols["pid"]].map(_nid),
        "brand_name": r[cols["brand"]] if cols["brand"] else None,
        "source": "nykaa",
    })
    reviews = reviews[reviews["product_id"].isin(pinfo["product_id"])]
    st["reviews_with_skin_type"] = int(len(reviews))
    st["skin_types"] = reviews["skin_type"].value_counts().to_dict()
    st["liked_rate"] = round(float(reviews["is_recommended"].mean()), 3) if len(reviews) else None
    rated = reviews.groupby("product_id").size()
    pinfo["reviews"] = pinfo["product_id"].map(rated).fillna(0).astype(int)
    st["products_written"] = int(len(pinfo))
    st["products_with_reviews"] = int((pinfo["reviews"] > 0).sum())
    st["by_category"] = pinfo["secondary_category"].value_counts().to_dict()
    st["top_brands"] = pinfo["brand_name"].value_counts().head(10).to_dict()

    # ---- photos from the companion products file
    images = pd.DataFrame(columns=["product_id", "image_url"])
    if products_path:
        pp = _read(products_path)
        pid, img = _find(pp, "product id"), _find(pp, "image")
        if pid and img:
            pp = pp[[pid, img]].dropna().drop_duplicates(pid)
            images = pd.DataFrame({"product_id": pp[pid].map(_nid), "image_url": pp[img].fillna("").astype(str).str.strip()})
            images["image_url"] = images["image_url"].str.replace(r"^//", "https://", regex=True)
            images = images[images["product_id"].isin(pinfo["product_id"]) & images["image_url"].str.startswith("http")]
    st["images"] = int(len(images))
    return pinfo, reviews, images, st


def main(argv=None):
    ap = argparse.ArgumentParser(description="Add Nykaa reviews to the SkinSense training data")
    ap.add_argument("--reviews", required=True, help="nyka_top_brands_cosmetics_product_reviews.csv")
    ap.add_argument("--products", help="nyka_popular_brands_products_*.csv (adds photos), optional")
    ap.add_argument("--out-dir", default=str(C.DATA_RAW))
    ap.add_argument("--images", default=str(C.LOOKUPS / "product_images.csv"))
    ap.add_argument("--loose", action="store_true",
                    help="also count 'great for oily skin' as the reviewer's skin type (more reviews, noisier)")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args(argv)

    pinfo, reviews, images, st = convert(a.reviews, a.products, a.loose, a.show)
    print(f"Nykaa reviews: {st['reviews']:,} reviews of {st['products']:,} products")
    print(f"  -> {st['skincare_products']:,} face-skincare products, {st['products_with_key_ingredients']:,} "
          f"with key ingredients in the title")
    print(f"  -> {st['skincare_reviews']:,} skincare reviews, {st['reviews_with_skin_type']:,} state the "
          f"reviewer's skin type  {st['skin_types']}")
    print(f"  liked (4-5 stars): {st['liked_rate']}")
    print(f"  products: {st['products_written']:,} ({st['products_with_reviews']:,} with skin-type reviews)  "
          f"{st['by_category']}")
    print(f"  top brands: {st['top_brands']}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "product_info.csv").exists():
        print(f"Note: Sephora's product_info.csv is not in {out}; `train` needs it there too.")
    pinfo.to_csv(out / "product_info_nykaa.csv", index=False)
    reviews.to_csv(out / "reviews_nykaa.csv", index=False)
    print(f"Wrote {out / 'product_info_nykaa.csv'} and {out / 'reviews_nykaa.csv'}")
    if len(images):
        img_path = Path(a.images)
        if img_path.exists():
            images = pd.concat([images, pd.read_csv(img_path)]).drop_duplicates("product_id")
        img_path.parent.mkdir(parents=True, exist_ok=True)
        images.to_csv(img_path, index=False)
        print(f"Wrote {st['images']:,} photo links -> {img_path}")
    if st["reviews_with_skin_type"] < 1000 and not a.loose:
        print("Tip: few reviews state a skin type. Re-run with --loose to also use 'great for oily skin'.")
    print("Next: python run.py train   (trains on Sephora + Nykaa together)")


if __name__ == "__main__":
    main()
