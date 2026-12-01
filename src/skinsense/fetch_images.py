"""Find real product photos on Open Beauty Facts (open database, photos under CC BY-SA).

    python run.py fetch-images                 # up to 300 products without a photo, most-reviewed first
    python run.py fetch-images --limit 1000    # more (Open Beauty Facts allows ~10 searches/minute)
    python run.py fetch-images --report        # just show how many products have photos

The Sephora Kaggle data has no image links, so photos are looked up by brand + product name.
A photo is used only when the brand matches and the names are similar enough; matches go to
data/images/<product_id>.jpg (works offline) and are listed in data/lookups/image_sources.csv
with the source page, for attribution. Every product tried is logged, so a re-run continues where
the last one stopped. Nykaa products get photos from the Nykaa products file (import-nykaa --products).
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

from . import config as C

API = "https://world.openbeautyfacts.org/cgi/search.pl"
USER_AGENT = "SkinSense-student-project/1.0 (skincare recommender; github.com/kkoena/SkinSense)"
IMAGE_DIR = C.ROOT / "data" / "images"
SOURCES = C.LOOKUPS / "image_sources.csv"
LOG = C.LOOKUPS / "image_lookup_log.csv"
INGREDIENTS = C.LOOKUPS / "obf_ingredients.csv"       # full ingredient lists found on Open Beauty Facts
WAIT_S = 6.5                     # Open Beauty Facts asks for at most ~10 search requests per minute


def _clean(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\(.*?\)|\b\d+(\.\d+)?\s*(ml|g|gm|oz|fl|%)\b|\bspf\s*\d+\b", " ", s)
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", s).split())


def _brand_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower().replace("&", "and"))


def http_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def http_bytes(url: str) -> bytes:
    # shop CDNs (Nykaa) often refuse non-browser requests, so identify as a browser for image files
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                               "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36 "
                                               + USER_AGENT, "Accept": "image/*,*/*"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


STOP = {"the", "with", "and", "for", "of", "a", "an", "in", "to", "by", "new", "your", "my", "&", "de", "la", "le",
        "et", "pour", "size", "travel", "mini", "jumbo", "full", "value", "set", "kit", "duo", "refill", "edition",
        "limited", "pack", "spf", "pa", "ml", "g", "oz", "fl"}


def _tokens(s: str, brand: str = "") -> set:
    drop = set(_clean(brand).split())
    return {t for t in _clean(s).split() if len(t) >= 3 and t not in STOP and t not in drop and not t.isdigit()}


def same_product(name_a: str, name_b: str, brand: str = "") -> bool:
    """Word-level check on top of the character similarity: almost all words of the shorter name must appear in the
    longer one. Stops near-misses within a brand ('Mandelic Acid 10%' vs 'Lactic Acid 10%', 'Eye Serum' vs 'Serum')."""
    a, b = _tokens(name_a, brand), _tokens(name_b, brand)
    if not a or not b:
        return False
    shared = len(a & b)
    small, large = sorted((len(a), len(b)))
    return shared / small >= 0.8 and shared / large >= 0.75


def best_match(brand: str, name: str, candidates: list[dict], threshold: float = 0.55) -> dict | None:
    """Pick the candidate with the same brand and the most similar name that has a front photo."""
    bk, nk = _brand_key(brand), _clean(name)
    best, best_s = None, threshold
    for c in candidates:
        img = c.get("image_front_url") or c.get("image_url")
        if not img:
            continue
        brands = [_brand_key(b) for b in str(c.get("brands", "")).split(",")]
        if not any(b and (b == bk or b in bk or bk in b) for b in brands):
            continue
        cn = _clean(c.get("product_name", ""))
        cn = cn[len(_clean(brand)):].strip() if cn.startswith(_clean(brand)) else cn
        s = SequenceMatcher(None, nk, cn).ratio()
        if s > best_s and same_product(name, c.get("product_name", ""), brand):
            best, best_s = {**c, "image": img, "score": round(s, 3)}, s
    return best


def search(brand: str, name: str, fetch=http_json) -> list[dict]:
    q = urllib.parse.urlencode({"search_terms": f"{brand} {_clean(name)}", "search_simple": 1, "action": "process",
                                "json": 1, "page_size": 10,
                                "fields": "code,product_name,brands,image_front_url,image_url,url,ingredients_text,"
                                          "ingredients_text_en"})
    return fetch(f"{API}?{q}").get("products", [])


def save_photo(pid: str, data: bytes) -> Path:
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((600, 600))
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    out = IMAGE_DIR / f"{pid}.jpg"
    im.save(out, quality=88)
    return out


def download_links(products: pd.DataFrame, get_bytes=http_bytes, log=print) -> dict:
    """Save photos that are only links (e.g. Nykaa) into data/images, so the app does not depend on the
    shop allowing its images to be shown on other sites."""
    links = C.LOOKUPS / "product_images.csv"
    if not links.exists():
        return {"links": 0, "saved": 0, "failed": 0}
    u = pd.read_csv(links).dropna()
    u["product_id"] = u["product_id"].astype(str)
    u = u[u["product_id"].isin(products.index.astype(str)) & u["image_url"].astype(str).str.startswith("http")]
    u = u[[not (IMAGE_DIR / f"{p}.jpg").exists() for p in u["product_id"]]]
    saved = failed = 0
    for i, (pid, url) in enumerate(zip(u["product_id"], u["image_url"]), 1):
        try:
            save_photo(pid, get_bytes(url)); saved += 1
        except Exception:
            failed += 1
        if i % 25 == 0 or i == len(u):
            log(f"  photo links: {i}/{len(u)} ({saved} saved, {failed} failed)")
    return {"links": int(len(u)), "saved": saved, "failed": failed}


def candidates(products: pd.DataFrame) -> pd.DataFrame:
    """Products with no photo yet, most-reviewed first."""
    have = set()
    if IMAGE_DIR.exists():
        have |= {f.stem for f in IMAGE_DIR.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")}
    urls = C.LOOKUPS / "product_images.csv"
    if urls.exists():
        have |= set(pd.read_csv(urls)["product_id"].astype(str))
    tried = set(pd.read_csv(LOG)["product_id"].astype(str)) if LOG.exists() else set()
    p = products[~products.index.astype(str).isin(have | tried)].copy()
    if "n_reviews" in p:
        p = p.sort_values("n_reviews", ascending=False)
    return p


def partial_ingredients(products: pd.DataFrame) -> pd.DataFrame:
    """Products whose ingredient list is only the key actives (Indian listings), not yet looked up."""
    note = products["ingredients_note"].astype(str) if "ingredients_note" in products else pd.Series("", index=products.index)
    p = products[note.str.contains("key ingredients|not listed", na=False)]
    done = set(pd.read_csv(INGREDIENTS)["product_id"].astype(str)) if INGREDIENTS.exists() else set()
    tried = set(pd.read_csv(LOG)["product_id"].astype(str)) if LOG.exists() else set()
    return p[~p.index.astype(str).isin(done | tried)]


def run(products: pd.DataFrame, limit: int = 300, download: bool = True, fetch=http_json, get_bytes=http_bytes,
        wait: float = WAIT_S, log=print, ingredients_first: bool = True) -> dict:
    # products with partial ingredient lists first (a full list helps the cheaper-alternative finder), then photos
    todo = pd.concat([partial_ingredients(products) if ingredients_first else products.iloc[:0], candidates(products)])
    todo = todo[~todo.index.duplicated()].head(limit)
    n_ing = 0
    found, errors = 0, 0
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    for i, (pid, r) in enumerate(todo.iterrows(), 1):
        status, src = "no match", ""
        try:
            m = best_match(r["brand_name"], r["product_name"], search(r["brand_name"], r["product_name"], fetch))
            ing = (m.get("ingredients_text_en") or m.get("ingredients_text") or "") if m else ""
            if m and len(str(ing).split(",")) >= 4:
                _append(INGREDIENTS, {"product_id": pid, "ingredients": " ".join(str(ing).split()),
                                      "source": "Open Beauty Facts"})
                n_ing += 1
            if m and not any((IMAGE_DIR / f"{pid}{x}").exists() for x in (".jpg", ".png", ".webp")):
                if download:
                    save_photo(pid, get_bytes(m["image"]))
                else:
                    _append(C.LOOKUPS / "product_images.csv", {"product_id": pid, "image_url": m["image"]})
                src = m.get("url") or f"https://world.openbeautyfacts.org/product/{m.get('code', '')}"
                _append(SOURCES, {"product_id": pid, "source": "Open Beauty Facts", "license": "CC BY-SA",
                                  "page": src, "image_url": m["image"], "match_score": m["score"]})
                status = "found"
                found += 1
        except Exception as ex:                      # network hiccup: log it and keep going
            status, errors = f"error: {type(ex).__name__}", errors + 1
        if not status.startswith("error"):           # errors are retried on the next run
            _append(LOG, {"product_id": pid, "status": status})
        log(f"[{i}/{len(todo)}] {status:>10}  {r['brand_name']} - {r['product_name']}")
        if i < len(todo):
            time.sleep(wait)
    return {"tried": int(len(todo)), "found": found, "errors": errors, "ingredient_lists": n_ing}


def _append(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def download_links(get_bytes=http_bytes, log=print, wait: float = 0.3) -> dict:
    """Save the photos behind data/lookups/product_images.csv (Nykaa, Purplle links) as local files.

    Some shops block their images when shown on other websites; local copies always display."""
    urls = C.LOOKUPS / "product_images.csv"
    if not urls.exists():
        return {"links": 0, "saved": 0, "failed": 0}
    links = pd.read_csv(urls).dropna()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    saved = failed = 0
    for i, (pid, url) in enumerate(zip(links["product_id"].astype(str), links["image_url"].astype(str)), 1):
        if any((IMAGE_DIR / f"{pid}{ext}").exists() for ext in (".jpg", ".png", ".webp")):
            continue
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(get_bytes(url))).convert("RGB")
            im.thumbnail((600, 600))
            im.save(IMAGE_DIR / f"{pid}.jpg", quality=88)
            saved += 1
        except Exception as ex:
            failed += 1
            log(f"  could not get {pid}: {type(ex).__name__}")
        if i % 50 == 0:
            log(f"  {i}/{len(links)} links checked, {saved} saved")
        time.sleep(wait)
    return {"links": int(len(links)), "saved": saved, "failed": failed}


def from_catalogue(products: pd.DataFrame, path, threshold: float = 0.6, get_bytes=http_bytes, log=print,
                   download: bool = True) -> dict:
    """Borrow photos from a shop catalogue CSV (e.g. the Nykaa products file, the Purplle dataset):
    the same product sold there, matched by brand + name, gives its photo. No web search needed."""
    from .import_india import _find, _read
    cat = _read(path)
    # "productId", "heroImage", "brandName" -> "product_id", "hero_image", "brand_name"
    cat.columns = [re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", str(c)).lower() for c in cat.columns]
    img_col = _find(cat, "hero image", "image", "img", "photo", exclude=("alt", "count"))
    ids = {str(i) for i in products.index}
    for c in cat.columns:                         # a column of ids we already use (Sephora productId) -> exact join
        if c == img_col:
            continue
        v = cat[c].astype(str).str.strip()
        if v.isin(ids).sum() >= 5 and img_col:
            have_photo = set(candidates_all(products).index.astype(str))
            hit = cat[v.isin(have_photo)].assign(_pid=v[v.isin(have_photo)])
            hit = hit[hit[img_col].astype(str).str.startswith("http")].drop_duplicates("_pid")
            rows = pd.DataFrame({"product_id": hit["_pid"].values, "image_url": hit[img_col].astype(str).values})
            if len(rows):
                urls = C.LOOKUPS / "product_images.csv"
                if urls.exists():
                    rows = pd.concat([rows, pd.read_csv(urls)]).drop_duplicates("product_id")
                rows.to_csv(urls, index=False)
            log(f"  matched by product id (column '{c}'): {len(hit):,} photo links")
            return {"checked": int(len(have_photo)), "found": int(len(hit)), "failed": 0}
    name = _find(cat, "product title", "product name", "title", "name", exclude=("brand", "url", "listing", "href",
                                                                                   "image", "unnamed"))
    brand, img = _find(cat, "brand"), img_col
    if not (name and img):
        raise ValueError(f"{path}: needs product-name and image columns, found {list(cat.columns)}")
    rows = pd.DataFrame({"product_name": cat[name].fillna("").astype(str),
                         "brands": cat[brand].fillna("").astype(str) if brand else cat[name].fillna("").astype(str).str.split().str[0],
                         "image_front_url": cat[img].fillna("").astype(str)})
    rows = rows[rows["image_front_url"].str.startswith("http")]
    by_brand: dict[str, list] = {}
    for r in rows.to_dict("records"):
        by_brand.setdefault(_brand_key(r["brands"]), []).append(r)
    todo = candidates_all(products)
    found = failed = 0
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    for pid, r in todo.iterrows():
        bk = _brand_key(r["brand_name"])
        pool = by_brand.get(bk) or [x for k, v in by_brand.items() if k and (k in bk or bk in k) for x in v]
        m = best_match(r["brand_name"], r["product_name"], pool, threshold) if pool else None
        if not m:
            continue
        try:
            if download:
                from PIL import Image
                im = Image.open(io.BytesIO(get_bytes(m["image"]))).convert("RGB")
                im.thumbnail((600, 600))
                im.save(IMAGE_DIR / f"{pid}.jpg", quality=88)
            else:
                _append(C.LOOKUPS / "product_images.csv", {"product_id": pid, "image_url": m["image"]})
            _append(SOURCES, {"product_id": pid, "source": Path(path).name, "license": "see dataset",
                              "page": "", "image_url": m["image"], "match_score": m["score"]})
            found += 1
            if found % 25 == 0:
                log(f"  {found} photos so far")
        except Exception as ex:
            failed += 1
            log(f"  could not get {pid}: {type(ex).__name__}")
    return {"checked": int(len(todo)), "found": found, "failed": failed}


def candidates_all(products: pd.DataFrame) -> pd.DataFrame:
    """Products with no photo yet (ignores the web-search log, so catalogue matching tries everything)."""
    have = set()
    if IMAGE_DIR.exists():
        have |= {f.stem for f in IMAGE_DIR.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")}
    urls = C.LOOKUPS / "product_images.csv"
    if urls.exists():
        have |= set(pd.read_csv(urls)["product_id"].astype(str))
    return products[~products.index.astype(str).isin(have)]


def report(products: pd.DataFrame) -> dict:
    left = len(candidates(products))
    tried = len(pd.read_csv(LOG)) if LOG.exists() else 0
    return {"products": int(len(products)), "with_photo_or_tried": int(len(products) - left), "tried": tried,
            "still_without_photo": int(left)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Find product photos on Open Beauty Facts")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--links-only", action="store_true", help="store image links instead of downloading photos")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--from-file", action="append", default=[],
                    help="shop catalogue CSV with product names + image links (Nykaa products, Purplle dataset); "
                         "photos of the same products are reused. Can be given more than once.")
    ap.add_argument("--from-links", action="store_true",
                    help="download the photos behind product_images.csv (Nykaa / Purplle) as local files")
    a = ap.parse_args(argv)
    if a.from_file:
        from .engine import SkinSenseEngine, default_bundle
        e = SkinSenseEngine(default_bundle())
        for f in a.from_file:
            r = from_catalogue(e.products, f, download=not a.links_only)
            print(f"{f}: {r['found']:,} photos matched for {r['checked']:,} products without one ({r['failed']} failed)")
        print("Restart the app to see them.")
        return
    if a.from_links:
        r = download_links()
        print(f"Photo links: {r['links']:,}, saved {r['saved']:,} new photos to {IMAGE_DIR} ({r['failed']:,} failed)")
        print("Restart the app to see them.")
        return
    from .engine import SkinSenseEngine, default_bundle
    e = SkinSenseEngine(default_bundle())
    prods = e.products.copy()
    if "n_reviews" not in prods and getattr(e, "_conf", None) is not None and "n_reviews" in e._conf:
        try:                                         # most-reviewed first: those show up in picks most
            prods["n_reviews"] = e._conf["n_reviews"].groupby(level=0).max().reindex(prods.index).fillna(0)
        except Exception:
            pass
    if a.report:
        print(report(prods)); return
    print("Step 1: saving photos that are already linked (Nykaa products) ...")
    d = download_links(prods)
    print(f"  {d['saved']} saved, {d['failed']} could not be downloaded, out of {d['links']} links")
    if a.limit <= 0:
        return
    print("Step 2: searching Open Beauty Facts for the rest ...")
    mins = a.limit * WAIT_S / 60
    print(f"Looking up photos for up to {a.limit} products (about {mins:.0f} min; Ctrl+C to stop, re-run to continue)")
    try:
        res = run(prods, a.limit, download=not a.links_only)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue.")
        return
    print(f"Done: {res['found']} photos and {res['ingredient_lists']} full ingredient lists found for {res['tried']} "
          f"products ({res['errors']} network errors, retried next time).")
    if res["ingredient_lists"]:
        print("Full ingredient lists are used by the app on restart (Purplle) and by import-nykaa + train (Nykaa).")
    print("Restart the app to see them. Photos: Open Beauty Facts, CC BY-SA (see data/lookups/image_sources.csv).")


if __name__ == "__main__":
    main()
