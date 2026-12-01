"""python run.py status: what the app will show, in one place (model, products, Indian products, photos, shop links)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config as C


def main(argv=None):
    from .engine import SkinSenseEngine, default_bundle
    path = default_bundle()
    print(f"Model: {path}" + ("   <- simulated demo model: run 'python run.py train' for the real one"
                              if "demo" in str(path) else ""))
    e = SkinSenseEngine(path)
    prods = e.products
    ids = [str(i) for i in prods.index]
    groups = {"Sephora": [i for i in ids if i.startswith("P")], "Nykaa (trained)": [i for i in ids if i.startswith("NK")],
              "Purplle catalogue": [i for i in ids if i.startswith("IN-PU-")],
              "Nykaa catalogue": [i for i in ids if i.startswith("IN-NY-")],
              "Other extra catalogues": [i for i in ids if i.startswith("IN-") and not i.startswith(("IN-PU-", "IN-NY-"))]}
    india = set(prods.index[prods["country"].eq("India")].astype(str)) if "country" in prods else set()
    scored = e.suitability[~e.suitability["abstain"]]["product_id"].astype(str)
    print(f"Products: {len(ids):,}   Indian: {len(india):,} ({len(india & set(scored)):,} with a confident score)")
    print(f"Extra catalogues: {e.extra_info}")
    print(f"{'source':<24}{'products':>9}{'photos':>9}{'shop page':>11}")
    for name, g in groups.items():
        if not g:
            continue
        photos = sum(e.image_src(i) is not None for i in g)
        shop = sum(any(l['kind'] == 'product' for l in e.buy_links(i)) for i in g)
        print(f"{name:<24}{len(g):>9,}{photos:>9,}{shop:>11,}")
    if "country" in prods:
        by = prods["country"].fillna("Sephora catalogue (US)")
        photo = pd.Series([e.has_photo(i) for i in prods.index], index=prods.index)
        print("By brand origin (products / with a real photo, which is what Simple mode shows):")
        for k, n in by.value_counts().items():
            print(f"  {k:<28}{n:>7,}{int(photo[by == k].sum()):>9,}")
    print("Every product also gets search links to Nykaa, Amazon India, Tira, Purplle, Flipkart and Myntra.")
    raw = C.ROOT / "data" / "raw_india"
    if raw.exists():
        print("Files in data/raw_india:", ", ".join(f.name for f in raw.glob("*.csv")) or "none")
    if not groups["Nykaa (trained)"]:
        print("Tip: no Nykaa products in the model -> run import-nykaa, then train.")
    if not groups["Nykaa catalogue"]:
        print("Tip: no Nykaa catalogue -> run import-catalogue --nykaa <nykaa products csv> (adds the skincare products from that file).")
    if not groups["Purplle catalogue"]:
        print("Tip: no Purplle products -> run import-purplle.")


if __name__ == "__main__":
    main()
