"""Plain-language layer for everyday users: skin quiz, concerns, friendly ingredient names and
one-glance explanations built from the model outputs."""
from __future__ import annotations

import pandas as pd

FRIENDLY = {
    "humectant": "hydrating ingredients (like hyaluronic acid, glycerin)",
    "barrier_lipid": "ceramides that support the skin barrier",
    "occlusive": "rich, sealing ingredients",
    "emollient": "softening oils & butters",
    "niacinamide": "niacinamide (oil control, redness, even tone)",
    "retinoid": "retinol (anti-ageing)",
    "retinol_alternative": "bakuchiol (gentle retinol alternative)",
    "aha": "exfoliating acids (AHA)",
    "bha": "salicylic acid (BHA, unclogs pores)",
    "pha": "gentle exfoliating acids (PHA)",
    "vitamin_c": "vitamin C (brightening, dark spots)",
    "benzoyl_peroxide": "benzoyl peroxide (acne)",
    "azelaic_acid": "azelaic acid (breakouts, redness, dark marks)",
    "sulfur": "sulfur",
    "peptide": "peptides (firmness, fine lines)",
    "antioxidant": "antioxidants (protect from pollution and sun damage)",
    "soothing": "soothing ingredients (like centella, aloe)",
    "uv_filter": "sun filters",
    "preservative": "preservatives",
    "sensitizer": "a known skin sensitiser",
    "fragrance": "added fragrance",
    "fragrance_allergen": "fragrance allergens",
    "essential_oil": "essential oils",
    "drying_alcohol": "drying alcohol",
    "comedogenic_oil": "pore-clogging oils",
    "harsh_surfactant": "harsh cleansing agents (sulfates)",
    "silicone": "silicones",
    "enzyme_exfoliant": "enzyme exfoliants",
    "brightening": "brightening ingredients",
}

CONCERNS = {
    "Breakouts & acne": {"boost": {"bha", "niacinamide", "benzoyl_peroxide", "azelaic_acid", "sulfur"},
                         "avoid": {"comedogenic_oil"}},
    "Dryness & tightness": {"boost": {"humectant", "barrier_lipid", "occlusive", "emollient"},
                            "avoid": {"drying_alcohol"}},
    "Dullness & dark spots": {"boost": {"vitamin_c", "brightening", "aha", "niacinamide"}, "avoid": set()},
    "Fine lines & ageing": {"boost": {"retinoid", "peptide", "retinol_alternative", "antioxidant"}, "avoid": set()},
    "Redness & sensitivity": {"boost": {"soothing", "barrier_lipid"},
                              "avoid": {"fragrance", "essential_oil", "drying_alcohol", "fragrance_allergen"}},
    "Oiliness & shine": {"boost": {"niacinamide", "bha"}, "avoid": {"occlusive", "comedogenic_oil"}},
    "Just the basics": {"boost": set(), "avoid": set()},
}
# formula basics that mean little to a shopper: not shown as reasons
BACKGROUND = {"preservative", "emulsifier", "solvent", "thickener", "ph_adjuster", "chelator", "colorant",
              "film_former", "surfactant", "silicone", "uv_filter"}
ING_USES = {"niacinamide": "controlling oil, calming redness and evening out skin tone",
            "bha": "unclogging pores and clearing breakouts", "aha": "exfoliating dull, rough skin",
            "vitamin_c": "brightening skin and fading dark spots", "retinoid": "fine lines, texture and breakouts",
            "humectant": "hydrating the skin", "barrier_lipid": "strengthening the skin barrier",
            "soothing": "calming irritated or red skin", "peptide": "firmness and fine lines",
            "azelaic_acid": "breakouts, redness and dark marks", "benzoyl_peroxide": "treating acne",
            "emollient": "softening dry skin", "occlusive": "locking in moisture",
            "antioxidant": "protecting skin from pollution and sun damage", "uv_filter": "sun protection",
            "brightening": "evening out skin tone", "pha": "gentle exfoliation", "sulfur": "treating spots",
            "retinol_alternative": "fine lines, gently", "enzyme_exfoliant": "gentle exfoliation",
            "preservative": "keeping the product safe to use", "fragrance": "scent only",
            "essential_oil": "scent, and sometimes soothing; can irritate sensitive skin"}
ASPECT_WORDS = {"effectiveness": "results", "texture": "texture", "application": "how it applies",
                "value": "value for money"}
SENSITIVE_AVOID = {"fragrance", "essential_oil", "drying_alcohol", "fragrance_allergen", "sensitizer"}

PRODUCT_TYPES = {"Anything": None, "Cleanser": "Cleansers", "Moisturiser": "Moisturizers", "Serum / treatment": "Treatments",
                 "Sunscreen": "Sunscreen", "Eye cream": "Eye Care", "Mask": "Masks"}

QUIZ = [
    ("By midday, my face usually looks…",
     {"Shiny all over": "oily", "Shiny on forehead & nose only": "combination",
      "Tight, dull or flaky": "dry", "Comfortable, not shiny": "normal"}),
    ("About an hour after washing my face, it feels…",
     {"Oily again": "oily", "Oily in some areas": "combination", "Tight or itchy": "dry", "Just fine": "normal"}),
    ("My pores are…",
     {"Large and visible everywhere": "oily", "Visible mostly on my nose": "combination",
      "Barely visible": "dry", "Small but visible up close": "normal"}),
    ("After I put on moisturiser, my skin…",
     {"Feels greasy quickly": "oily", "Is fine on cheeks but greasy on the T-zone": "combination",
      "Soaks it up and still wants more": "dry", "Feels just right": "normal"}),
    ("Pressing a tissue on my face at noon leaves…",
     {"Oil marks from everywhere": "oily", "Oil only from forehead and nose": "combination",
      "Nothing at all": "dry", "A tiny bit": "normal"}),
    ("In winter or in an air-conditioned room, my skin…",
     {"Stays oily": "oily", "Gets dry on the cheeks only": "combination",
      "Gets flaky or rough": "dry", "Barely changes": "normal"}),
    ("By the afternoon, sunscreen or makeup…",
     {"Slides off or looks greasy": "oily", "Looks shiny on the T-zone only": "combination",
      "Clings to dry patches": "dry", "Stays put": "normal"}),
]
SENSITIVE_Q = ("Does your skin often sting, itch or turn red with new products?", ["Yes, often", "Sometimes", "Rarely"])

# context questions (optional): they change advice and filters, not the skin type
AGE_GROUPS = ["Prefer not to say", "Under 18", "18-24", "25-34", "35-44", "45+"]
SEXES = ["Prefer not to say", "Female", "Male", "Other"]
BREAKOUT_AREAS = ["I rarely break out", "Mostly jawline / chin", "Mostly forehead / T-zone", "Mostly cheeks", "All over"]
CYCLE_Q = ("Do your breakouts flare up before your period?", ["Not applicable", "Yes, usually", "Sometimes", "No"])


def quiz_votes(answers: list[str]) -> dict:
    """answers: chosen skin types from QUIZ (the first question counts double)."""
    votes: dict[str, float] = {}
    for i, a in enumerate(answers):
        if a:
            votes[a] = votes.get(a, 0) + (2 if i == 0 else 1)
    return votes


def quiz_result(answers: list[str]) -> str:
    v = quiz_votes(answers)
    return max(v, key=v.get) if v else "normal"


def combine_with_photo(votes: dict, photo_type: str | None, photo_confidence: float = 0.6) -> tuple[str, str]:
    """Answers decide; a face photo is supplementary evidence worth up to ~1.5 answers.

    Lighting (flash, indoor bulbs, sweat) easily makes skin look oily in a photo, so when the photo disagrees with
    the answers the answers win and the note says so. Returns (skin type, note)."""
    total = sum(votes.values()) or 1
    from_answers = max(votes, key=votes.get) if votes else "normal"
    if not photo_type:
        return from_answers, ""
    v = dict(votes)
    weight = 1.5 * max(0.3, min(photo_confidence, 1.0))
    v[photo_type] = v.get(photo_type, 0) + weight
    final = max(v, key=v.get)
    share = votes.get(from_answers, 0) / total
    if photo_type == from_answers:
        return final, f"Your photo agrees with your answers ({photo_type})."
    if final == from_answers:
        why = (" Photos often look shinier than skin really is under flash or indoor light."
               if photo_type in ("oily", "combination") else "")
        return final, f"Your photo looked {photo_type}, but your answers point to {from_answers}, so we went with your answers.{why}"
    return final, (f"Your answers were split ({share:.0%} for {from_answers}), so the photo ({photo_type}) "
                   f"tipped the result to {final}.")


def context_advice(age: str, sex: str, area: str, cycle: str, concern: str | None = None) -> dict:
    """Plain advice from age, sex and breakout pattern. Returns {notes, avoid_groups, suggest_concern}."""
    notes, avoid, suggest = [], set(), None
    hormonal_pattern = area == "Mostly jawline / chin"
    cyclical = cycle in ("Yes, usually", "Sometimes")
    adult = age not in ("Under 18", "Prefer not to say")
    if (sex == "Female" and adult and (hormonal_pattern or cyclical)) or (hormonal_pattern and cyclical):
        notes.append("Breakouts along the jawline and chin, or ones that flare before your period, are often "
                     "hormonal. Gentle actives like azelaic acid, niacinamide and salicylic acid can help, but "
                     "hormonal acne often needs a dermatologist's treatment, so see one if it is persistent or painful.")
        suggest = "Breakouts & acne"
    elif hormonal_pattern:
        notes.append("Jawline and chin breakouts can be linked to hormones, shaving irritation or touching the "
                     "face. If they last for months, a dermatologist can check the cause.")
        suggest = "Breakouts & acne"
    elif area == "Mostly forehead / T-zone":
        notes.append("Forehead breakouts are often linked to oil, hair products or sweat. Lightweight, "
                     "non-comedogenic products and salicylic acid tend to help.")
        suggest = "Breakouts & acne"
    elif area == "All over":
        notes.append("Breakouts all over the face are worth showing to a dermatologist if they don't improve "
                     "in 8-12 weeks with a simple routine.")
        suggest = "Breakouts & acne"
    if age == "Under 18":
        notes.append("For teenage skin we leave out strong anti-ageing actives like retinoids and keep things "
                     "gentle: cleanser, moisturiser, sunscreen, plus salicylic acid or niacinamide for spots.")
        avoid |= {"retinoid"}
    elif age in ("35-44", "45+"):
        notes.append("From your mid-30s, daily sunscreen and ingredients like retinol, peptides and vitamin C "
                     "do the most for fine lines and uneven tone.")
        if not suggest and concern in (None, "Just the basics"):
            suggest = "Fine lines & ageing"
    if sex == "Male" and area != "I rarely break out":
        notes.append("If you shave, irritation and ingrown hairs can look like acne; a gentle, fragrance-free "
                     "routine helps.")
    return {"notes": notes, "avoid_groups": avoid, "suggest_concern": suggest}


def friendly(group: str) -> str:
    return FRIENDLY.get(group, group.replace("_", " "))


def confidence_words(level: str | None) -> tuple[str, str]:
    """(css level, words)"""
    return {"High": ("high", "High confidence"), "Medium": ("medium", "Moderate confidence"),
            "Low": ("low", "Low confidence")}.get(level or "", ("none", "Not enough data"))


def match_words(p: float) -> tuple[str, str]:
    """(css level, words)"""
    if p != p:          # NaN
        return "none", "Not enough data"
    if p >= .85:
        return "great", "Excellent match"
    if p >= .75:
        return "good", "Good match"
    if p >= .6:
        return "fair", "Fair match"
    return "poor", "Not recommended for you"


def explain(engine, pid: str, skin_type: str) -> dict:
    """Everything a layperson needs about one product, in plain words."""
    s = engine.predict_suitability(pid, skin_type)
    ex = engine.explain_prediction(pid, skin_type, top=6)
    rk = engine.get_reaction_risk(pid, skin_type)
    rp = engine.review_profile(pid)
    level, verdict = match_words(s["p_suitable"])
    pros = [friendly(d["ingredient_group"]) for d in ex.get("drivers", [])
            if d["effect_pp"] >= 0.5 and d["ingredient_group"] not in BACKGROUND][:3]
    cons = [friendly(d["ingredient_group"]) for d in ex.get("drivers", [])
            if d["effect_pp"] <= -0.5 and d["ingredient_group"] not in BACKGROUND][:3]
    liked, disliked = [], []
    for a in rp.get("aspects", []):
        if a["aspect"] in ("reaction", "context", "duration") or a["sentiment"] is None:
            continue
        if a["mention_rate"] >= 0.08:
            word = ASPECT_WORDS.get(a["aspect"], a["aspect"])
            if a["sentiment"] > .2:
                liked.append(word)
            elif a["sentiment"] < -.2:
                disliked.append(word)
    risk = rk.get("risk_level", "unknown")
    risk_text = {"low": "Low: few reviewers with your skin type reported irritation or breakouts",
                 "medium": "Moderate: some reviewers with your skin type reported irritation or breakouts",
                 "high": "High: many reviewers with your skin type reported irritation or breakouts",
                 "elevated": "Contains ingredients often linked to irritation for your skin type"}.get(
        risk, "Not enough reviews from your skin type yet")
    c_level, c_words = confidence_words(s.get("confidence"))
    return {"product": s["product"], "price_inr": s["price_inr"], "p": s["p_suitable"], "level": level,
            "verdict": verdict, "pros": pros, "cons": cons, "liked": liked[:4], "disliked": disliked[:3],
            "risk": risk, "risk_text": risk_text, "quote": (rk.get("review_evidence") or [None])[0],
            "confidence_level": c_level, "confidence_words": c_words,
            "reviews": s.get("evidence_reviews", 0), "abstain": s["abstain"],
            "made_for": _listed(engine, pid, "made_for"), "listed_concern": _listed(engine, pid, "listed_concern"),
            "ingredients_note": _listed(engine, pid, "ingredients_note")}


def _listed(engine, pid: str, col: str) -> str:
    """Optional catalogue fields (e.g. the skin types a retailer lists a product for)."""
    if col not in engine.products or pid not in engine.products.index:
        return ""
    v = engine.products.at[pid, col]
    return v if isinstance(v, str) and v.strip() and v != "nan" else ""


def recommend(engine, skin_type: str, concern: str, category: str | None, budget: float | None,
              sensitive: bool = False, profile=None, n: int = 3, origin: str | None = None,
              avoid_groups: set | None = None):
    """Top products for a person, nudged towards ingredients that suit their concern."""
    import numpy as np
    df = engine.personalized_picks(profile or engine.new_profile(), skin_type, category, budget, n=400)
    if df.empty:
        return df
    if origin and "country" in engine.products:
        df = df[engine.products.loc[df.index, "country"].eq(origin).values]
        if len(df) < n:
            # few confident picks from this origin (new catalogues have no reviews yet): also show its
            # lower-confidence products, ranked by the model's estimate; the card says confidence is low
            prods = engine.products
            s_ = engine.suitability
            s_ = s_[(s_["skin_type"] == skin_type) & s_["abstain"]
                    & s_["product_id"].map(prods["country"]).eq(origin).values
                    & ~s_["product_id"].isin(df.index)].set_index("product_id")
            if category:
                s_ = s_[prods.loc[s_.index, "secondary_category"].eq(category).values]
            if budget:
                s_ = s_[(prods.loc[s_.index, "price_inr"] <= budget).values]
            if len(s_):
                extra = pd.DataFrame({"product": [engine.name(i) for i in s_.index], "general": s_["p_suitable"].values,
                                      "personal": s_["p_suitable"].values - 0.2,
                                      "price_inr": prods.loc[s_.index, "price_inr"].values,
                                      "secondary_category": prods.loc[s_.index, "secondary_category"].values},
                                     index=s_.index)
                df = pd.concat([df, extra])
        if df.empty:
            return df
    c = CONCERNS.get(concern, CONCERNS["Just the basics"])
    avoid = set(c["avoid"]) | (SENSITIVE_AVOID if sensitive else set()) | set(avoid_groups or ())
    groups = {p: engine.optimizer.groups.get(p, set()) for p in df.index}
    df = df[[not (groups[p] & avoid) for p in df.index]]
    boost = np.array([len(groups[p] & c["boost"]) for p in df.index], float)
    df = df.assign(score=df["personal"] + 0.04 * np.minimum(boost, 2),
                   helps_with=[", ".join(friendly(g) for g in sorted(groups[p] & c["boost"]))[:80] for p in df.index])
    return df.sort_values("score", ascending=False).head(n)


ING_NAMES = {"ascorbic acid": "vitamin C", "sodium hyaluronate": "hyaluronic acid", "tocopherol": "vitamin E",
             "panthenol": "panthenol (B5)", "curcuma longa root extract": "turmeric",
             "crocus sativus flower extract": "saffron", "azadirachta indica leaf extract": "neem",
             "glycyrrhiza glabra root extract": "licorice", "centella asiatica extract": "centella (cica)",
             "aloe barbadensis leaf juice": "aloe vera", "melaleuca alternifolia leaf oil": "tea tree",
             "camellia sinensis leaf extract": "green tea", "oryza sativa extract": "rice", "kaolin": "clay",
             "rosa damascena flower water": "rose water", "butyrospermum parkii butter": "shea butter",
             "palmitoyl tripeptide-1": "peptides", "ceramide np": "ceramides", "zinc pca": "zinc"}


def friendly_ing(inci: str) -> str:
    """'sodium hyaluronate' -> 'hyaluronic acid' (plain names for the key actives)."""
    return ING_NAMES.get(inci, inci)
