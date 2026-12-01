"""SkinSenseEngine - loads trained artifacts and exposes fast tools for the app and chat.

Performance notes
* Suitability for every product x skin type is precomputed at training time
  (`suitability` table) -> O(1) lookups instead of model calls.
* Product name search uses a prebuilt lowercase index.
* Counterfactual explanations run one batched model call per request (and are cached).
"""
from __future__ import annotations

import difflib
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .explain import counterfactuals
from .feedback import PreferenceProfile, group_matrix
from .formulation import compare_formulations
from .knowledge_graph import KnowledgeGraph
from .optimizer import RoutineOptimizer, RoutineRequest
from .routine import check_routine, product_groups, screen_routine
from .suitability import skin_onehot


IMAGE_DIR = C.ROOT / "data" / "images"
IMAGE_URLS = C.LOOKUPS / "product_images.csv"      # optional: product_id,image_url
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp")


def default_bundle() -> Path:
    env = os.getenv("SKINSENSE_BUNDLE")
    if env:
        return Path(env)
    real = C.MODELS / "skinsense_bundle.joblib"
    return real if real.exists() else C.MODELS / "demo_bundle.joblib"


class SkinSenseEngine:
    def __init__(self, bundle_path: Path | str | None = None, load_extra_catalogues: bool = True):
        self.bundle_path = Path(bundle_path) if bundle_path else default_bundle()
        b = joblib.load(self.bundle_path)
        self.__dict__.update(b)
        self.kg = KnowledgeGraph(b["kg"]) if b.get("kg") is not None else None
        # extra catalogues (e.g. Indian brands in data/extra/*.csv), scored without retraining
        self.extra_info = {"products": 0, "error": None}
        if load_extra_catalogues:
            try:
                from .catalog_extra import SKIPPED, extend_engine, load_extra
                extra = load_extra()
                if not extra.empty:
                    self.extra_info["products"] = extend_engine(self, extra)
                if SKIPPED:
                    self.extra_info["error"] = "skipped " + "; ".join(SKIPPED)
            except Exception as ex:             # a bad CSV must never stop the app
                self.extra_info["error"] = f"{type(ex).__name__}: {ex}"
        self._fix_origins()
        self._build_index()
        self._explain_cache: dict = {}
        self._optimizer = None
        self._G = None
        self.is_demo = bool(b.get("is_demo", False))
        self._img_cache: dict = {}
        self._img_urls = {}
        if IMAGE_URLS.exists():
            try:
                u = pd.read_csv(IMAGE_URLS)
                self._img_urls = dict(zip(u["product_id"].astype(str), u["image_url"].astype(str)))
            except Exception:
                self._img_urls = {}

    def _build_index(self):
        pn = self.products["product_name"] if "product_name" in self.products else \
            pd.Series(self.products.index, index=self.products.index)
        self._names = (self.products["brand_name"].astype(str) + " - " + pn.astype(str))
        self._lower = {pid: n.lower() for pid, n in self._names.items()}
        self._pname_lower = sorted(((pid, str(n).lower()) for pid, n in pn.items()), key=lambda x: -len(x[1]))
        self._lookup = {v: k for k, v in self._lower.items()}
        st = self.suitability
        self._suit = {(p, s_): (float(ps), bool(a), r) for p, s_, ps, a, r in
                      st[["product_id", "skin_type", "p_suitable", "abstain", "abstain_reason"]]
                      .itertuples(index=False)}
        self._risk = self.risk.set_index(["product_id", "skin_type"]).sort_index()
        conf_cols = [c for c in ["confidence", "confidence_score", "confidence_reasons", "n_reviews",
                                 "model_std", "ingredient_mapping"] if c in st]
        self._conf = st.set_index(["product_id", "skin_type"])[conf_cols] if conf_cols else None
        if "country" not in self.products:
            self.products["country"] = np.nan

    def origin(self, pid: str) -> str | None:
        c = self.products.loc[pid, "country"] if "country" in self.products else None
        return c if isinstance(c, str) else None

    def _fix_origins(self):
        """'country' = where the BRAND is from: Indian / Korean brands; other brands bought from Indian shops are
        'International'. Sephora products also get 'Korea' / 'India' when the brand is Korean / Indian."""
        from .brands import origin_of
        p = self.products
        old = p["country"] if "country" in p else pd.Series(None, index=p.index, dtype=object)
        sold = old.fillna("").astype(str).isin(["India", "Korea", "International"])
        p["country"] = [origin_of(b, bool(s_)) for b, s_ in zip(p["brand_name"].astype(str), sold)]
        p["country"] = p["country"].astype(object)

    # ---------------------------------------------------------------- helpers
    def name(self, pid: str) -> str:
        return self._names.get(pid, pid)

    def search_all(self, query: str, n: int = 60) -> list[str]:
        """Product ids matching every word of the query in the name, brand, category or ingredients."""
        words = [w for w in query.lower().split() if w]
        if not words:
            return []
        if getattr(self, "_search_text", None) is None or len(self._search_text) != len(self.products):
            p = self.products
            inci = p["inci"].map(lambda x: " ".join(x) if isinstance(x, (list, tuple)) else "") if "inci" in p else ""
            self._search_text = (p["brand_name"].astype(str) + " " + p["product_name"].astype(str) + " "
                                 + p["secondary_category"].astype(str) + " " + inci).str.lower()
        t = self._search_text
        hit = t.apply(lambda s_: all(w in s_ for w in words))
        name_hit = (self.products["brand_name"].astype(str) + " " + self.products["product_name"].astype(str)).str.lower() \
            .apply(lambda s_: all(w in s_ for w in words))
        order = (name_hit.astype(int) * 2 + hit.astype(int))[hit].sort_values(ascending=False)
        return [str(i) for i in order.index[:n]]

    def search_products(self, query: str, n: int = 5) -> list[dict]:
        q = query.lower().strip()
        hits = [pid for pid, low in self._lower.items() if q and q in low][:n]
        if len(hits) < n and q:
            close = difflib.get_close_matches(q, list(self._lookup), n=n, cutoff=0.45)
            hits += [self._lookup[c] for c in close if self._lookup[c] not in hits]
        return [self.card(p) for p in hits[:n]]

    def find_in_text(self, text: str, max_n: int = 4) -> list[str]:
        """Product names mentioned verbatim in free text (longest names first)."""
        t, found, used = text.lower(), [], []
        for pid, pname in self._pname_lower:
            if len(pname) >= 6 and pname in t and not any(pname in u for u in used):
                found.append(pid); used.append(pname)
                if len(found) >= max_n:
                    break
        return found

    def resolve(self, product: str) -> str | None:
        if product in self.products.index:
            return product
        hits = self.search_products(product, 1)
        return hits[0]["product_id"] if hits else None

    def card(self, pid: str) -> dict:
        p = self.products.loc[pid]
        return {"product_id": pid, "name": self.name(pid), "price_inr": int(round(p["price_inr"])),
                "category": p["secondary_category"]}

    def _row(self, pid: str, skin_type: str) -> pd.DataFrame:
        r = pd.DataFrame({"skin_type": [skin_type]})
        pf = self.product_features.reindex([pid]); pf.index = r.index
        return pd.concat([skin_onehot(r["skin_type"]), pf], axis=1).reindex(
            columns=self.model.feature_cols, fill_value=0.0).astype(np.float32)

    def suit(self, pid: str, skin_type: str) -> tuple[float, bool, str]:
        return self._suit.get((pid, skin_type), (float("nan"), True, "unknown product"))

    # ---------------------------------------------------------------- tools
    def predict_suitability(self, product: str, skin_type: str) -> dict:
        pid = self.resolve(product)
        if pid is None:
            return {"error": f"Product '{product}' not found"}
        p, abstain, reason = self.suit(pid, skin_type)
        out = {"product_id": pid, "product": self.name(pid), "skin_type": skin_type,
               "p_suitable": p, "abstain": abstain, "abstain_reason": reason,
               "price_inr": int(round(self.products.loc[pid, "price_inr"]))}
        if self._conf is not None and (pid, skin_type) in self._conf.index:
            c = self._conf.loc[(pid, skin_type)]
            out.update(confidence=str(c.get("confidence")), confidence_score=round(float(c.get("confidence_score", 0)), 2),
                       confidence_reasons=str(c.get("confidence_reasons") or ""),
                       evidence_reviews=int(c.get("n_reviews", 0)))
        return out

    def best_skin_types(self, product: str) -> dict:
        pid = self.resolve(product)
        return {st: round(self.suit(pid, st)[0], 3) for st in C.SKIN_TYPES} if pid else {}

    def explain_prediction(self, product: str, skin_type: str, top: int = 5) -> dict:
        pid = self.resolve(product)
        if pid is None:
            return {"error": f"Product '{product}' not found"}
        key = (pid, skin_type, top)
        if key not in self._explain_cache:
            X = self._row(pid, skin_type)
            self._explain_cache[key] = (counterfactuals(self.model, self._explain_data, X, top=top),
                                        float(self.model.proba(X)[0]))
        cfs, p = self._explain_cache[key]
        return {"product": self.name(pid), "skin_type": skin_type, "p_suitable": p,
                "drivers": [{"ingredient_group": c["group"],
                             "effect_pp": round(c["effect_of_group"] * 100, 1),
                             "suitability_without_it": round(c["without_group"] * 100, 1)}
                            for c in cfs]}

    def get_reaction_risk(self, product: str, skin_type: str) -> dict:
        pid = self.resolve(product)
        if pid is None:
            return {"error": f"Product '{product}' not found"}
        groups = product_groups(self.product_features, pid)
        sig = self.signals[(self.signals["signal"]) & (self.signals["group"].isin(groups))
                           & (self.signals["skin_type"].isin([skin_type, "all"]))]
        sn = self.snippets
        snippets = sn[(sn["product_id"] == pid) & (sn["skin_type"] == skin_type)]["text"].head(3).tolist()
        base = {"product": self.name(pid), "skin_type": skin_type,
                "signalled_ingredient_groups": sig[["group", "skin_type", "MH_OR_within_category"]]
                .round(2).to_dict("records"), "review_evidence": snippets}
        if (pid, skin_type) not in self._risk.index:
            level = "elevated" if any(s["skin_type"] == skin_type for s in base["signalled_ingredient_groups"]) \
                else "unknown"
            return {**base, "risk_level": level,
                    "note": "No reviews from this skin type; based on ingredient signals only"}
        r = self._risk.loc[(pid, skin_type)]
        return {**base, "risk_level": str(r["risk_level"]),
                "reaction_rate_pct": round(float(r["reaction_rate"]) * 100, 1),
                "category_rate_pct": round(float(r["category_rate"]) * 100, 1),
                "relative_risk": round(float(r["relative_risk"]), 2), "reviews": int(r["reviews"])}

    def find_dupes(self, product: str, skin_type: str, k: int = 3,
                   max_price_inr: float | None = None, min_suitability: float = 0.5) -> dict:
        pid = self.resolve(product)
        if pid is None:
            return {"error": f"Product '{product}' not found"}
        high_risk = set(self.risk.loc[(self.risk["skin_type"] == skin_type)
                                      & (self.risk["risk_level"] == "high"), "product_id"])
        d = self.recommender.find_dupes(pid, k=k * 3, exclude=high_risk,
                                        suitability=lambda p: self.suit(p, skin_type)[0],
                                        min_suitability=min_suitability)
        if max_price_inr:
            d = d[d["price_inr"] <= max_price_inr]
        d = d.head(k)
        return {"original": self.name(pid),
                "original_price_inr": int(round(self.products.loc[pid, "price_inr"])),
                "original_p_suitable": round(self.suit(pid, skin_type)[0], 3),
                "dupes": [{"product_id": r.product_id, "product": self.name(r.product_id),
                           "price_inr": int(round(r.price_inr)), "saves_inr": int(round(r.saves_inr)),
                           "similarity": round(float(r.similarity), 2),
                           "p_suitable": round(float(r.p_suitable), 2)} for r in d.itertuples()]}

    def top_picks(self, skin_type: str, category: str | None = None, max_price_inr: float | None = None,
                  avoid_high_risk: bool = True, n: int = 5) -> list[dict]:
        t = self.suitability[(self.suitability["skin_type"] == skin_type) & (~self.suitability["abstain"])]
        t = t.join(self.products[["price_inr", "secondary_category"]], on="product_id")
        if category:
            t = t[t["secondary_category"] == category]
        if max_price_inr:
            t = t[t["price_inr"] <= max_price_inr]
        if avoid_high_risk:
            bad = set(self.risk.loc[(self.risk["skin_type"] == skin_type)
                                    & (self.risk["risk_level"] == "high"), "product_id"])
            t = t[~t["product_id"].isin(bad)]
        t = t.sort_values("p_suitable", ascending=False).head(n)
        return [{**self.card(r.product_id), "p_suitable": round(float(r.p_suitable), 3)}
                for r in t.itertuples()]

    def compare(self, products: list[str], skin_type: str) -> pd.DataFrame:
        rows = []
        for x in products:
            pid = self.resolve(x)
            if not pid:
                continue
            s = self.predict_suitability(pid, skin_type)
            rk = self.get_reaction_risk(pid, skin_type)
            ex = self.explain_prediction(pid, skin_type, top=3)
            top = ex["drivers"][0] if ex.get("drivers") else None
            rows.append({"Product": self.name(pid), "Price (₹)": s["price_inr"],
                         "Suitability": "Not enough evidence" if s["abstain"] else f"{s['p_suitable']:.0%}",
                         "Reaction risk": rk.get("risk_level", "unknown"),
                         "Ingredient groups": ", ".join(sorted(product_groups(self.product_features, pid))),
                         "Top driver": f"{top['ingredient_group']} ({top['effect_pp']:+.1f} pts)" if top else "-"})
        return pd.DataFrame(rows)

    def check_routine(self, products: list[str], sensitive: bool = False) -> dict:
        pids = [p for p in (self.resolve(x) for x in products) if p]
        issues = check_routine(pids, self.product_features, self.products, sensitive)
        return {"products": [self.name(p) for p in pids], "issues": issues,
                "verdict": "No conflicts found" if not issues else f"{len(issues)} issue(s) found"}

    # ---------------------------------------------------------------- v3: review intelligence
    def review_profile(self, product: str) -> dict:
        pid = self.resolve(product)
        prof = getattr(self, "review_profiles", None)
        if pid is None or prof is None or pid not in prof.index:
            return {"product": self.name(pid) if pid else product, "aspects": [], "note": "Not enough reviews"}
        r = prof.loc[pid]
        q = self.quotes[self.quotes["product_id"] == pid] if getattr(self, "quotes", None) is not None else None
        aspects = []
        for a in ["effectiveness", "texture", "application", "value", "duration", "context", "reaction"]:
            rate = float(r.get(f"asp_{a}", 0) or 0)
            if rate <= 0:
                continue
            sent = r.get(f"sent_{a}")
            aspects.append({"aspect": a, "mention_rate": round(rate, 3),
                            "sentiment": None if pd.isna(sent) else round(float(sent), 2),
                            "quote": (q[q["aspect"] == a]["quote"].head(1).tolist() or [None])[0] if q is not None else None})
        return {"product": self.name(pid), "n_reviews": int(r["n_reviews"]), "aspects": aspects}

    # ---------------------------------------------------------------- v3: value & formulation
    def value(self, product: str) -> dict:
        pid = self.resolve(product)
        if pid is None:
            return {"error": f"Product '{product}' not found"}
        r = self.products.loc[pid]
        out = {"product": self.name(pid), "price_inr": int(round(r["price_inr"]))}
        for k in ["size_ml", "price_per_10ml_inr", "category_price_pct", "category_per_ml_pct"]:
            if k in r and pd.notna(r[k]):
                out[k] = float(r[k])
        if "category_per_ml_pct" in out:
            pct = out["category_per_ml_pct"]
            out["value_label"] = "budget per mL" if pct <= .33 else ("premium per mL" if pct >= .67 else "mid-range per mL")
        return out

    def compare_formulations(self, a: str, b: str) -> dict:
        pa, pb = self.resolve(a), self.resolve(b)
        if not pa or not pb:
            return {"error": "Product not found"}
        out = compare_formulations(self.products.loc[pa, "inci"], self.products.loc[pb, "inci"],
                                   self._explain_data.ingredient_to_groups)
        if self.kg:
            out["graph"] = self.kg.explain_similarity(pa, pb)
        return {"first": self.name(pa), "second": self.name(pb), **out}

    # ---------------------------------------------------------------- v3: knowledge graph
    def ingredient_info(self, name: str) -> dict:
        if not self.kg:
            return {"error": "Knowledge graph not available"}
        info = self.kg.ingredient_info(name)
        if "example_products" in info:
            info["example_products"] = [self.name(p) for p in info["example_products"]]
        return info

    def explain_similarity(self, a: str, b: str) -> dict:
        pa, pb = self.resolve(a), self.resolve(b)
        if not (pa and pb and self.kg):
            return {"error": "Product not found"}
        return {"first": self.name(pa), "second": self.name(pb), **self.kg.explain_similarity(pa, pb)}

    # ---------------------------------------------------------------- v3: routine optimizer
    @property
    def optimizer(self) -> RoutineOptimizer:
        if self._optimizer is None:
            self._optimizer = RoutineOptimizer(self.products, self.product_features, self.suitability, self.risk)
        return self._optimizer

    def build_routine(self, skin_type: str, budget_inr: float = 3000, max_steps: int = 4,
                      required: list[str] | None = None, exclude_groups: list[str] | None = None,
                      owned: list[str] | None = None, sensitive: bool = False,
                      profile: PreferenceProfile | None = None, compare: bool = False,
                      allowed: set | None = None) -> dict:
        owned_ids = [p for p in (self.resolve(x) for x in (owned or [])) if p]
        q = RoutineRequest(skin_type, float(budget_inr), int(max_steps),
                           list(required) if required is not None else ["Cleansers", "Moisturizers", "Sunscreen"],
                           list(exclude_groups or []), owned_ids, bool(sensitive))
        q.allowed = set(allowed) if allowed else None
        if profile is not None and profile.feedback:
            sh = profile.shift(self.groups_matrix)
            q.personal_shift = (0.15 * sh).to_dict()
        res = self.optimizer.solve_milp(q)
        for st_ in res["steps"]:
            st_["product"] = self.name(st_["product_id"])
        if compare:
            g = self.optimizer.solve_greedy(q)
            res["greedy_comparison"] = {"total_utility": g["total_utility"], "total_cost_inr": g["total_cost_inr"],
                                        "missing_required": g["missing_required"]}
        res["screening"] = screen_routine([s_["product_id"] for s_ in res["steps"]], self.product_features)
        return res

    def screen_routine(self, products: list[str], reported_discomfort: bool = False) -> dict:
        pids = [p for p in (self.resolve(x) for x in products) if p]
        return screen_routine(pids, self.product_features, self.products, reported_discomfort)

    # ---------------------------------------------------------------- v3: feedback personalisation
    @property
    def groups_matrix(self) -> pd.DataFrame:
        if self._G is None:
            self._G = group_matrix(self.product_features)
        return self._G

    def new_profile(self) -> PreferenceProfile:
        G = self.groups_matrix
        return PreferenceProfile([g for g in G.columns if (G[g] > 0).sum() >= 5])

    def personalized_picks(self, profile: PreferenceProfile, skin_type: str, category: str | None = None,
                           max_price_inr: float | None = None, n: int = 8) -> pd.DataFrame:
        t = self.suitability[(self.suitability["skin_type"] == skin_type) & (~self.suitability["abstain"])]
        t = t.set_index("product_id")
        p_pers = profile.personalize(t["p_suitable"], self.groups_matrix)
        df = pd.DataFrame({"general": t["p_suitable"], "personal": p_pers}).join(
            self.products[["price_inr", "secondary_category"]])
        if category:
            df = df[df["secondary_category"] == category]
        if max_price_inr:
            df = df[df["price_inr"] <= max_price_inr]
        bad = set(self.risk.loc[(self.risk["skin_type"] == skin_type) & (self.risk["risk_level"] == "high"), "product_id"])
        tried = {p for p, _ in profile.feedback}
        df = df[~df.index.isin(bad | tried)]
        df["general_rank"] = df["general"].rank(ascending=False, method="first").astype(int)
        df = df.sort_values("personal", ascending=False).head(n)
        df.insert(0, "product", [self.name(p) for p in df.index])
        return df

    # ---------------------------------------------------------------- where to buy
    STORES = {"nykaa": "Nykaa", "purplle": "Purplle", "amazon": "Amazon India", "flipkart": "Flipkart",
              "sephora": "Sephora", "myntra": "Myntra", "tira": "Tira", "ulta": "Ulta"}

    def _shop_links(self) -> dict:
        if getattr(self, "_shop_cache", None) is None:
            f = C.LOOKUPS / "shop_links.csv"
            self._shop_cache = {}
            if f.exists():
                try:
                    for r in pd.read_csv(f).to_dict("records"):
                        self._shop_cache.setdefault(str(r["product_id"]), []).append(r)
                except Exception:
                    pass
        return self._shop_cache

    def buy_links(self, pid: str) -> list[dict]:
        """Shops for a product: the product page we have (with its listed price), then search links.

        Listed prices come from the datasets (collected 2022-2024), so they are a guide, not today's price.
        Search links have no price: the shop shows the current one."""
        from urllib.parse import quote_plus, urlparse
        if pid not in self.products.index:
            return []
        p = self.products.loc[pid]
        brand, name = str(p.get("brand_name", "")), str(p.get("product_name", ""))
        q = quote_plus(f"{brand} {name}".strip())
        price = p.get("price_inr")
        price_txt = f"₹{int(round(price)):,}" if price == price and price is not None else ""
        links, seen = [], set()
        src = p.get("source_url")
        if isinstance(src, str) and src.startswith("http"):
            host = urlparse(src).netloc.lower()
            store = next((v for k, v in self.STORES.items() if k in host), host.replace("www.", ""))
            links.append({"store": store, "url": src, "price": price_txt, "kind": "product"})
            seen.add(store)
        for x in self._shop_links().get(str(pid), []):         # e.g. the same product on Tira (import-catalogue --shop)
            if x["store"] not in seen and str(x["url"]).startswith("http"):
                pr = x.get("price_inr")
                links.append({"store": x["store"], "url": x["url"],
                              "price": f"₹{int(round(pr)):,}" if pr == pr and pr else "", "kind": "product"})
                seen.add(x["store"])
        indian = str(p.get("country", "")) == "India"
        if not indian and str(pid).startswith("P") and "Sephora US" not in seen:   # Sephora (US) catalogue
            links.append({"store": "Sephora US", "url": f"https://www.sephora.com/search?keyword={q}",
                          "price": f"{price_txt} (US price, converted)" if price_txt else "", "kind": "search"})
            seen.add("Sephora")
        slug = "-".join(f"{brand} {name}".lower().split())[:80]
        for store, url in (("Nykaa", f"https://www.nykaa.com/search/result/?q={q}"),
                           ("Amazon India", f"https://www.amazon.in/s?k={q}"),
                           ("Tira", f"https://www.tirabeauty.com/search?q={q}"),
                           ("Purplle", f"https://www.purplle.com/search?q={q}"),
                           ("Flipkart", f"https://www.flipkart.com/search?q={q}"),
                           ("Myntra", f"https://www.myntra.com/{quote_plus(slug)}?rawQuery={q}")):
            if store not in seen:
                links.append({"store": store, "url": url, "price": "", "kind": "search"})
        return links

    # ---------------------------------------------------------------- product photos
    def has_photo(self, pid: str) -> bool:
        """Cheap check (no image decoding): a photo file or an image link exists for this product."""
        if getattr(self, "_photo_ids", None) is None:
            files = {f.stem for f in IMAGE_DIR.iterdir() if f.suffix.lower() in IMAGE_EXT} if IMAGE_DIR.exists() else set()
            links = {k for k, v in self._img_urls.items() if str(v).startswith("http")}
            self._photo_ids = files | links
        return str(pid) in self._photo_ids

    def image_src(self, pid: str) -> str | None:
        """Photo for a product: data/images/<product_id>.jpg|png|webp, or a URL from
        data/lookups/product_images.csv. Returns an <img> src (data URI or URL) or None."""
        if pid in self._img_cache:
            return self._img_cache[pid]
        src = None
        for ext in IMAGE_EXT:
            f = IMAGE_DIR / f"{pid}{ext}"
            if f.exists():
                try:
                    import base64
                    import io
                    from PIL import Image
                    im = Image.open(f).convert("RGB")
                    im.thumbnail((420, 420))
                    buf = io.BytesIO(); im.save(buf, format="JPEG", quality=85)
                    src = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
                except Exception:
                    src = None
                break
        if src is None and pid in self._img_urls and self._img_urls[pid].startswith("http"):
            src = self._img_urls[pid]
        self._img_cache[pid] = src
        return src

    def save_image(self, pid: str, data: bytes) -> Path:
        from PIL import Image
        import io
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.thumbnail((900, 900))
        for ext in IMAGE_EXT:                      # replace any older photo
            (IMAGE_DIR / f"{pid}{ext}").unlink(missing_ok=True)
        path = IMAGE_DIR / f"{pid}.jpg"
        im.save(path, format="JPEG", quality=88)
        self._img_cache.pop(pid, None)
        self._photo_ids = None
        return path

    def product_reviews(self, pid: str, skin_type: str | None = None, k: int = 3) -> list[dict]:
        """Real reviews of this product, people with the same skin type first, mixing praise and criticism."""
        c = getattr(self, "corpus", None)
        if c is None or len(c) == 0:
            return []
        r = c[c["product_id"] == pid]
        if r.empty:
            return []
        r = r.assign(_same=(r["skin_type"] == skin_type) if skin_type else False,
                     _len=r["text"].str.len().clip(80, 400))
        good_col = "is_recommended" if "is_recommended" in r else ("rating" if "rating" in r else None)
        if good_col:
            good = r[good_col] >= (4 if good_col == "rating" else 1)
            pos = r[good].sort_values(["_same", "_len"], ascending=False)
            neg = r[~good].sort_values(["_same", "_len"], ascending=False)
            pick = pd.concat([pos.head(k - 1 if len(neg) else k), neg.head(1)]).head(k)
        else:
            pick = r.sort_values(["_same", "_len"], ascending=False).head(k)
        out = []
        for row in pick.itertuples():
            t = " ".join(str(row.text).split())
            out.append({"text": t if len(t) <= 300 else t[:297].rsplit(" ", 1)[0] + "...",
                        "skin_type": row.skin_type, "rating": int(getattr(row, "rating", 0) or 0) or None,
                        "liked": bool(getattr(row, "is_recommended", 1) >= 1) if good_col else None,
                        "source": getattr(row, "source", None) if isinstance(getattr(row, "source", None), str) else None})
        return out

    def review_count(self, pid: str) -> int:
        c = getattr(self, "corpus", None)
        return int((c["product_id"] == pid).sum()) if c is not None and len(c) else 0

    # ---------------------------------------------------------------- dupes for partial ingredient lists
    def actives(self, pid: str) -> set:
        """Key actives in a product (the ingredients Indian product titles name), for products whose full
        ingredient list is unknown."""
        from .import_nykaa import KEY_INGREDIENTS
        known = {inci for _, inci in KEY_INGREDIENTS if inci}
        inci = self.products.loc[pid, "inci"] if "inci" in self.products else []
        inci = list(inci) if isinstance(inci, (list, tuple)) else []
        found = {i for i in inci[:15] if i in known}             # actives near the top of the list
        name = str(self.products.loc[pid, "product_name"])
        from .import_nykaa import key_ingredients
        return found | set(key_ingredients(name))

    def active_dupes(self, pid: str, skin_type: str, k: int = 3, origin: str | None = "India") -> list[dict]:
        """Cheaper products in the same category sharing the original's key actives.

        Works when ingredient lists are incomplete (most Indian listings name only the hero actives), where the
        full-formula dupe finder cannot compare products."""
        if pid not in self.products.index:
            return []
        p = self.products
        mine = self.actives(pid)
        if not mine:
            return []
        cand = p[(p["secondary_category"] == p.loc[pid, "secondary_category"]) & (p["price_inr"] < p.loc[pid, "price_inr"])
                 & (p.index != pid)]
        if origin and "country" in p:
            cand = cand[cand["country"].eq(origin)]
        rows = []
        for c in cand.index:
            theirs = self.actives(c)
            shared = mine & theirs
            if not shared:
                continue
            score = len(shared) / len(mine | theirs)
            rows.append((score, c, shared))
        rows.sort(key=lambda t: (-t[0], p.loc[t[1], "price_inr"]))
        out = []
        for score, c, shared in rows[:k]:
            ps = self.suit(c, skin_type)[0]
            out.append({"product_id": c, "product": self.name(c), "price_inr": int(round(p.loc[c, "price_inr"])),
                        "saves_inr": int(round(p.loc[pid, "price_inr"] - p.loc[c, "price_inr"])),
                        "shared_actives": sorted(shared), "similarity": round(score, 2),
                        "p_suitable": round(float(ps), 2) if ps == ps else None})
        return out

    def warm_up(self):
        """Build the review search index in the background so the first chat answer is quick."""
        import threading

        def _build():
            try:
                self.evidence("skin", k=1)
            except Exception:
                pass
        threading.Thread(target=_build, daemon=True).start()

    def evidence(self, query: str, k: int = 4, product: str | None = None) -> list[dict]:
        if getattr(self, "_retriever", None) is None:
            import threading
            if not hasattr(self, "_retriever_lock"):
                self._retriever_lock = threading.Lock()
            with self._retriever_lock:
                if getattr(self, "_retriever", None) is None:
                    from .rag import EvidenceIndex
                    self._retriever = EvidenceIndex(self.corpus)
        pid = self.resolve(product) if product else None
        return self._retriever.search(query, k, product_id=pid)
