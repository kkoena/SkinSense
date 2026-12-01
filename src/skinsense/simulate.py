"""Realistic data simulator with KNOWN ground truth.

Creates `product_info.csv` and `reviews_*.csv` with exactly the Kaggle Sephora schema, so the
whole app runs without downloading anything. Because the true effects are known, the simulation
also serves as a *validation study*: does SkinSense recover the effects we planted?

Planted ground truth (saved to simulation_truth.json):
  * suitability effects per ingredient function group x skin type (logit scale)
  * adverse-reaction risk multipliers per function group x skin type
  * confounding by indication: acne treatments are bought more by acne-prone (oily) users,
    who have a higher baseline breakout rate, so crude ROR overstates; MH within category corrects
  * a fairness issue: noisier labels for deep / rich skin tones (the audit should find a gap)
  * user taste clusters, so co-liked recommendations carry real signal
  * incentivized reviews that are more positive (the filter should matter)

All brands and products are fictional.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SKIN = ["combination", "dry", "normal", "oily"]
TONES = ["porcelain", "fair", "light", "lightMedium", "medium", "mediumTan", "tan", "deep", "rich"]
NOISY_TONES = {"deep", "rich"}

BRANDS = ["Lumiere Lab", "Dewdrop & Co", "Veda Botanica", "Kora Skin", "Nimbus Derm", "Petal Theory",
          "Aqualis", "Saffron Ritual", "Moonleaf", "Clearwave", "Haldi House", "Bare Science",
          "Velvet Root", "Oasis Ritual", "Pure Atelier", "Glacier Skin", "Tula Rasa", "Mira Labs",
          "Ember & Oat", "Sol Society", "Neem Theory", "Halo Derm", "Cloud Nine Skin", "Rosewater Co"]

# category -> (product types, base INCI)
CATEGORIES = {
    "Moisturizers": (["Cream", "Gel Cream", "Lotion", "Barrier Cream", "Water Cream"],
                     ["Water", "Glycerin", "Caprylic/Capric Triglyceride", "Cetearyl Alcohol", "Dimethicone",
                      "Butylene Glycol", "Squalane", "Carbomer", "Sodium Hydroxide", "Phenoxyethanol",
                      "Ethylhexylglycerin", "Xanthan Gum", "Disodium EDTA", "Tocopherol"]),
    "Treatments": (["Serum", "Essence", "Ampoule", "Booster", "Concentrate"],
                   ["Water", "Propanediol", "Glycerin", "Pentylene Glycol", "Butylene Glycol",
                    "Sodium Hyaluronate", "Hydroxyethylcellulose", "Phenoxyethanol", "Ethylhexylglycerin",
                    "Xanthan Gum", "Citric Acid", "Disodium EDTA"]),
    "Cleansers": (["Gel Cleanser", "Foaming Cleanser", "Cleansing Balm", "Cream Cleanser", "Micellar Water"],
                  ["Water", "Glycerin", "Cocamidopropyl Betaine", "Sodium Cocoyl Isethionate",
                   "Decyl Glucoside", "Sodium Chloride", "Citric Acid", "Phenoxyethanol", "Sodium Benzoate"]),
    "Sunscreen": (["Sunscreen SPF 50", "Sun Gel SPF 30", "Mineral SPF 40", "Sun Fluid SPF 50"],
                  ["Water", "Ethylhexyl Methoxycinnamate", "Octocrylene", "Butyl Methoxydibenzoylmethane",
                   "Glycerin", "Dimethicone", "Silica", "Phenoxyethanol", "Tocopherol"]),
    "Eye Care": (["Eye Cream", "Eye Gel", "Eye Serum"],
                 ["Water", "Glycerin", "Caprylic/Capric Triglyceride", "Caffeine", "Sodium Hyaluronate",
                  "Cetearyl Alcohol", "Phenoxyethanol", "Ethylhexylglycerin", "Carbomer"]),
    "Masks": (["Clay Mask", "Sleeping Mask", "Sheet Mask", "Exfoliating Mask"],
              ["Water", "Kaolin", "Bentonite", "Glycerin", "Butylene Glycol", "Phenoxyethanol",
               "Xanthan Gum", "Titanium Dioxide"]),
    "Toners": (["Toner", "Exfoliating Toner", "Hydrating Toner", "Mist"],
               ["Water", "Butylene Glycol", "Glycerin", "Sodium PCA", "Panthenol", "Phenoxyethanol",
                "Citric Acid", "Disodium EDTA"]),
}
CAT_WEIGHTS = [0.26, 0.24, 0.14, 0.1, 0.08, 0.09, 0.09]

# function group -> (INCI options, headline word for product names)
ACTIVES = {
    "humectant":        (["Hyaluronic Acid", "Sodium PCA", "Urea", "Trehalose", "Betaine"], "Hydra"),
    "barrier_lipid":    (["Ceramide NP", "Ceramide AP", "Cholesterol", "Phytosphingosine"], "Ceramide"),
    "niacinamide":      (["Niacinamide"], "Niacinamide"),
    "retinoid":         (["Retinol", "Retinyl Palmitate", "Hydroxypinacolone Retinoate"], "Retinol"),
    "aha":              (["Glycolic Acid", "Lactic Acid", "Mandelic Acid"], "AHA"),
    "bha":              (["Salicylic Acid", "Betaine Salicylate"], "BHA Clarifying"),
    "vitamin_c":        (["Ascorbic Acid", "Sodium Ascorbyl Phosphate", "3-O-Ethyl Ascorbic Acid"], "Vitamin C"),
    "benzoyl_peroxide": (["Benzoyl Peroxide"], "Acne Control"),
    "soothing":         (["Centella Asiatica Extract", "Madecassoside", "Allantoin", "Aloe Barbadensis Leaf Juice"], "Cica Calm"),
    "peptide":          (["Palmitoyl Tripeptide-1", "Acetyl Hexapeptide-8", "Copper Tripeptide-1"], "Peptide"),
    "comedogenic_oil":  (["Cocos Nucifera (Coconut) Oil", "Isopropyl Myristate", "Theobroma Cacao (Cocoa) Seed Butter"], "Nourishing"),
    "drying_alcohol":   (["Alcohol Denat.", "SD Alcohol 40-B"], "Mattifying"),
    "fragrance":        (["Fragrance", "Parfum"], "Rose"),
    "fragrance_allergen": (["Linalool", "Limonene", "Citronellol", "Geraniol"], None),
    "essential_oil":    (["Lavandula Angustifolia (Lavender) Oil", "Citrus Limon (Lemon) Peel Oil",
                          "Melaleuca Alternifolia (Tea Tree) Leaf Oil"], "Botanical"),
    "occlusive":        (["Petrolatum", "Cera Alba", "Lanolin"], "Rich"),
    "brightening":      (["Alpha-Arbutin", "Tranexamic Acid", "Glycyrrhiza Glabra (Licorice) Root Extract"], "Bright"),
}
# probability that a product of a category carries an active group
ACTIVE_RATES = {
    "Moisturizers": dict(humectant=.6, barrier_lipid=.35, niacinamide=.2, retinoid=.08, comedogenic_oil=.18,
                         fragrance=.3, essential_oil=.1, occlusive=.25, soothing=.25, peptide=.15),
    "Treatments": dict(humectant=.5, niacinamide=.3, retinoid=.22, aha=.15, bha=.12, vitamin_c=.2,
                       peptide=.15, brightening=.15, fragrance=.15, soothing=.15, drying_alcohol=.05),
    "Cleansers": dict(bha=.2, benzoyl_peroxide=.12, aha=.08, fragrance=.35, essential_oil=.12,
                      comedogenic_oil=.1, soothing=.12, drying_alcohol=.05),
    "Sunscreen": dict(humectant=.3, niacinamide=.15, drying_alcohol=.3, fragrance=.2, soothing=.15),
    "Eye Care": dict(humectant=.5, peptide=.35, retinoid=.15, vitamin_c=.1, occlusive=.15, fragrance=.1),
    "Masks": dict(aha=.2, bha=.15, humectant=.35, comedogenic_oil=.12, fragrance=.3, essential_oil=.15,
                  drying_alcohol=.1, soothing=.15),
    "Toners": dict(aha=.25, bha=.18, humectant=.4, drying_alcohol=.2, fragrance=.25, essential_oil=.12,
                   niacinamide=.15, soothing=.15),
}

# --- ground truth: suitability effects (logit) by skin type
SUIT_EFFECTS = {
    "comedogenic_oil": dict(oily=-1.6, combination=-1.1, normal=-0.2, dry=0.4),
    "drying_alcohol":  dict(dry=-1.3, normal=-0.3, combination=0.0, oily=0.3),
    "fragrance":       dict(dry=-0.5, normal=-0.2, combination=-0.2, oily=-0.2),
    "essential_oil":   dict(dry=-0.6, normal=-0.3, combination=-0.3, oily=-0.3),
    "humectant":       dict(dry=0.8, normal=0.3, combination=0.2, oily=0.1),
    "barrier_lipid":   dict(dry=0.9, normal=0.3, combination=0.2, oily=0.0),
    "occlusive":       dict(dry=0.6, normal=0.0, combination=-0.4, oily=-0.9),
    "niacinamide":     dict(oily=0.7, combination=0.5, normal=0.2, dry=0.1),
    "bha":             dict(oily=0.6, combination=0.4, normal=0.0, dry=-0.5),
    "retinoid":        dict(dry=-0.5, normal=-0.1, combination=0.0, oily=0.1),
    "aha":             dict(dry=-0.2, normal=0.1, combination=0.1, oily=0.1),
    "soothing":        dict(dry=0.3, normal=0.2, combination=0.2, oily=0.2),
}
# --- ground truth: adverse-reaction multipliers (relative risk) by skin type
REACTION_RR = {
    "comedogenic_oil": dict(oily=4.0, combination=3.0, normal=1.4, dry=1.0),
    "drying_alcohol":  dict(dry=3.0, normal=1.5, combination=1.3, oily=1.0),
    "fragrance":       dict(dry=1.8, normal=1.5, combination=1.5, oily=1.5),
    "essential_oil":   dict(dry=2.2, normal=1.8, combination=1.8, oily=1.8),
    "retinoid":        dict(dry=2.5, normal=1.8, combination=1.6, oily=1.4),
    "aha":             dict(dry=1.8, normal=1.3, combination=1.2, oily=1.1),
    "benzoyl_peroxide": dict(dry=2.5, normal=1.6, combination=1.3, oily=1.0),
}
NULL_GROUPS = ["peptide", "brightening", "vitamin_c"]     # truly no reaction effect (sanity check)

ADJ = ["Daily", "Ultra", "Pure", "Gentle", "Advanced", "Supreme", "Light", "Deep", "Overnight", "Fresh"]

GOOD = ["Absolutely love this, my skin feels {feel}.", "Holy grail for my {skin} skin.",
        "No breakouts at all and it {verb}.", "Didn't irritate me even once, very gentle.",
        "It helped my redness and my skin looks {feel}.", "This cleared my breakouts within a few weeks.",
        "Great texture, absorbs fast, my skin looks {feel}.", "Repurchased three times, works for my {skin} skin.",
        "Good for acne-prone skin, no clogged pores.", "Makes my skin {feel} without feeling greasy."]
FEEL = ["soft", "plump", "hydrated", "glowy", "calm", "smooth", "balanced", "bright"]
VERB = ["layers well under makeup", "keeps me hydrated all day", "controls my shine", "evened my tone"]
NEUTRAL_BAD = ["Didn't do much for me, not worth the price.", "Texture is too sticky for my liking.",
               "Pilled under my sunscreen.", "The packaging leaked and it's overpriced.",
               "Honestly nothing special compared to drugstore options.", "Too heavy for {skin} skin."]
BREAKOUT = ["This broke me out badly, so many new pimples.", "Clogged my pores within a week, tiny bumps everywhere.",
            "Gave me a cystic breakout on my chin.", "Broke me out along my jawline, had to stop.",
            "My skin started breaking out after three days."]
IRRITATION = ["It burned and stung the moment I applied it.", "Left my cheeks red with a rash, very irritating.",
              "Made my skin itchy and inflamed.", "Caused redness and burning, returned it.",
              "Way too harsh, my face was stinging for an hour."]
ALLERGY = ["I had an allergic reaction with hives on my neck.", "Swelling around my eyes the next morning, allergic."]
PURGE = ["Some purging in the first two weeks, then my skin cleared up.",
         "Expect purging at first, but it was worth it."]
# aspect-tagged sentence banks: aspect -> (positive sentences, negative sentences)
ASPECT_BANK = {
    "effectiveness": (["My skin feels so {feel} now.", "It really keeps my oiliness under control.",
                       "My dark spots have visibly faded.", "Skin looks plumper and smoother."],
                      ["It did nothing for my dryness.", "Didn't help my oiliness at all.",
                       "Saw zero difference in my texture."]),
    "texture": (["The texture is lightweight and silky.", "Not greasy at all, feels like water."],
                ["Way too sticky for me.", "Feels greasy and heavy on the skin."]),
    "application": (["Absorbs quickly and layers well under sunscreen.", "Spreads easily, a little goes on smoothly."],
                    ["It pills under my makeup.", "Hard to spread and leaves a white cast."]),
    "value": (["Great value for the price.", "A little goes a long way, the jar lasts months."],
              ["Overpriced for such a tiny size.", "Not worth the money at all."]),
    "duration": (["After two weeks of use I noticed a real difference.", "Been using it for three months now."],
                 ["After a month I gave up on it.", "Used it for six weeks with no change."]),
    "context": (["As someone with {skin} skin, I was careful choosing this.", "I use it at night after my vitamin C serum."],
                ["I tried it as the last step of my routine.", "I paired it with my usual cleanser."]),
}
# aspects mentioned by the base sentences (so the gold labels are complete)
GOOD_TAGS = [{"effectiveness"}, {"context"}, {"effectiveness"}, set(), {"effectiveness"},
             {"effectiveness", "duration"}, {"texture", "application", "effectiveness"},
             {"effectiveness", "context"}, {"effectiveness", "context"}, {"effectiveness", "texture"}]
BAD_TAGS = [{"effectiveness", "value"}, {"texture"}, {"application"}, {"value"}, {"effectiveness"},
            {"texture", "context"}]
REACTION_DURATION = {"Clogged my pores within a week, tiny bumps everywhere.",
                     "My skin started breaking out after three days.", "Gave me a cystic breakout on my chin.",
                     "Swelling around my eyes the next morning, allergic.",
                     "It burned and stung the moment I applied it.",
                     "Way too harsh, my face was stinging for an hour."}
HYPOTHETICAL = ["If you have sensitive skin it might sting a little.", "Some people say it can break you out.",
                "My sister said it gave her a rash, but I was fine.", "Be careful, it could cause redness if you over-use it."]
NEGATED_REACTION = ["No breakouts at all, which is rare for me.", "It didn't irritate my skin even once.",
                    "Zero redness or burning."]
INCENTIVE = [" I received this product for free from Influenster.", " Received this product complimentary for testing.",
             " I got this for free in exchange for my honest review."]


def _product_name(rng, brand, cat, groups):
    words = [ACTIVES[g][1] for g in groups if ACTIVES[g][1]]
    head = rng.choice(words) if words else rng.choice(ADJ)
    pct = {"Niacinamide": " 10%", "Retinol": " 0.5%", "AHA": " 7%", "BHA Clarifying": " 2%"}.get(head, "")
    ptype = rng.choice(CATEGORIES[cat][0])
    return f"{rng.choice(ADJ)} {head}{pct} {ptype}"


def simulate(out_dir, n_products: int = 1200, n_users: int = 9000, mean_reviews_per_user: float = 4.0,
             seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cats = list(CATEGORIES)

    # ---------------------------------------------------------------- products
    products, pgroups = [], {}
    for i in range(n_products):
        pid = f"P{100000 + i}"
        cat = rng.choice(cats, p=CAT_WEIGHTS)
        base = list(CATEGORIES[cat][1])
        groups = [g for g, pr in ACTIVE_RATES[cat].items() if rng.random() < pr]
        if "fragrance" in groups and rng.random() < .7:
            groups.append("fragrance_allergen")
        inci = base[:]
        for g in groups:
            opts = ACTIVES[g][0]
            for ing in rng.choice(opts, size=min(len(opts), int(rng.integers(1, 3))), replace=False):
                # actives near the top (high concentration) or the end (low concentration)
                pos = int(rng.integers(1, 4)) if rng.random() < .5 else len(inci)
                inci.insert(pos, ing)
        if "fragrance_allergen" in groups:          # allergens are always listed at the end
            inci = [x for x in inci if x not in ACTIVES["fragrance_allergen"][0]] + \
                list(rng.choice(ACTIVES["fragrance_allergen"][0], 2, replace=False))
        brand = rng.choice(BRANDS)
        tier = rng.choice(["budget", "mid", "prestige"], p=[.35, .45, .2])
        price = float(np.round({"budget": rng.uniform(9, 22), "mid": rng.uniform(22, 48),
                                "prestige": rng.uniform(48, 140)}[tier], 2))
        ing_field = [", ".join(inci) + "."]
        if rng.random() < .08:
            ing_field = ["Mini size:", ", ".join(inci), "Full size:", ", ".join(inci)]
        products.append({
            "product_id": pid, "product_name": _product_name(rng, brand, cat, groups),
            "brand_id": BRANDS.index(brand), "brand_name": brand,
            "loves_count": int(rng.integers(50, 200_000)), "rating": np.nan, "reviews": np.nan,
            "size": rng.choice(["0.5 oz/ 15 mL", "1 oz/ 30 mL", "1.7 oz/ 50 mL", "2.5 oz/ 75 mL", "3.4 oz/ 100 mL",
                                "5 oz/ 150 mL"], p=[.1, .35, .25, .1, .12, .08]), "ingredients": str(ing_field), "price_usd": price,
            "value_price_usd": price, "sale_price_usd": np.nan, "limited_edition": 0, "new": 0,
            "online_only": int(rng.random() < .2), "out_of_stock": 0, "sephora_exclusive": int(rng.random() < .3),
            "highlights": np.nan, "primary_category": "Skincare", "secondary_category": cat,
            "tertiary_category": ("Blemish & Acne Treatments" if set(groups) & {"bha", "benzoyl_peroxide"}
                                  and cat in ("Treatments", "Cleansers", "Toners", "Masks")
                                  else f"{cat} - {rng.choice(['Face', 'Targeted', 'Daily'])}"),
        })
        pgroups[pid] = set(groups)
    for j in range(60):   # some non-skincare products that must be filtered out
        products.append({"product_id": f"M{j}", "product_name": f"Lip Tint {j}", "brand_name": "Kora Skin",
                         "ingredients": str(["Ricinus Communis Seed Oil, Wax"]), "price_usd": 20.0,
                         "primary_category": "Makeup", "secondary_category": "Lip", "tertiary_category": "Lip"})
    pdf = pd.DataFrame(products)
    sk = pdf[pdf["primary_category"] == "Skincare"].reset_index(drop=True)
    quality = rng.normal(0, 0.35, len(sk))           # unobserved product quality
    pid_idx = {p: i for i, p in enumerate(sk["product_id"])}

    # taste clusters: users prefer products sharing a "profile" -> co-liked signal
    profiles = ["hydration", "acne", "anti-aging", "brightening", "minimal"]
    prof_groups = {"hydration": {"humectant", "barrier_lipid", "occlusive"},
                   "acne": {"bha", "benzoyl_peroxide", "niacinamide"},
                   "anti-aging": {"retinoid", "peptide", "aha"},
                   "brightening": {"vitamin_c", "brightening", "aha"},
                   "minimal": {"soothing"}}
    affinity = np.array([[len(pgroups[p] & prof_groups[pr]) for pr in profiles] for p in sk["product_id"]], float)

    # ---------------------------------------------------------------- users & reviews
    rows, gold = [], []
    sk_type_p = {"combination": .34, "dry": .22, "normal": .2, "oily": .24}
    for u in range(n_users):
        skin = rng.choice(SKIN, p=list(sk_type_p.values()))
        tone = rng.choice(TONES, p=[.03, .12, .17, .18, .16, .12, .1, .07, .05])
        acne_prone = rng.random() < {"oily": .55, "combination": .4, "normal": .15, "dry": .1}[skin]
        sensitive = rng.random() < .25
        prof = "acne" if acne_prone and rng.random() < .6 else rng.choice(profiles)
        pi = profiles.index(prof)
        # choose products: affinity to profile + popularity; acne-prone users buy acne treatments
        w = np.exp(1.3 * affinity[:, pi] + 0.8 * quality)
        w = w / w.sum()
        k = max(1, int(rng.poisson(mean_reviews_per_user)))
        chosen = rng.choice(len(sk), size=min(k, len(sk)), replace=False, p=w)
        for ci in chosen:
            pid = sk.loc[ci, "product_id"]
            g = pgroups[pid]
            logit = 1.75 + quality[ci] + 0.35 * affinity[ci, pi]
            logit += sum(SUIT_EFFECTS[x][skin] for x in g if x in SUIT_EFFECTS)
            if sensitive and g & {"fragrance", "essential_oil", "drying_alcohol", "retinoid", "aha"}:
                logit -= 0.6
            # adverse reaction (latent): baseline depends on the person (acne-prone -> more breakouts)
            base = 0.03 + (0.10 if acne_prone else 0) + (0.03 if sensitive else 0)
            rr = np.prod([REACTION_RR[x][skin] for x in g if x in REACTION_RR] or [1.0])
            reacted = rng.random() < min(base * rr, 0.85)
            if reacted:
                logit -= 2.2
            p_rec = 1 / (1 + np.exp(-logit))
            rec = rng.random() < p_rec
            if tone in NOISY_TONES and rng.random() < 0.22:     # planted fairness issue: label noise
                rec = rng.random() < 0.8
            incentivized = rng.random() < 0.06
            if incentivized:
                rec = rec or rng.random() < 0.5                  # free products get rosier reviews

            fmt = dict(skin=skin, feel=rng.choice(FEEL), verb=rng.choice(VERB))
            sents, aspects, polarity = [], set(), {}
            personal_reaction = False
            if reacted:
                if acne_prone or "comedogenic_oil" in g or "occlusive" in g:
                    rs = rng.choice(BREAKOUT)
                elif rng.random() < .1:
                    rs = rng.choice(ALLERGY)
                else:
                    rs = rng.choice(IRRITATION)
                sents.append(rs)
                aspects.add("reaction"); personal_reaction = True
                if rs in REACTION_DURATION:
                    aspects.add("duration")
                if rec:
                    sents.append("Still, it worked once my skin adjusted."); aspects.add("effectiveness")
            elif "retinoid" in g and rng.random() < .12:
                sents.append(rng.choice(PURGE)); aspects |= {"duration", "effectiveness"}
                polarity["duration"] = 1
            else:
                bank, tags = (GOOD, GOOD_TAGS) if rec else (NEUTRAL_BAD, BAD_TAGS)
                j = int(rng.integers(len(bank)))
                sents.append(bank[j].format(**fmt))
                for a_ in tags[j]:
                    aspects.add(a_); polarity[a_] = 1 if rec else -1
            for asp in rng.choice(list(ASPECT_BANK), size=int(rng.integers(0, 3)), replace=False):
                pos_s, neg_s = ASPECT_BANK[asp]
                good = rec if rng.random() < .85 else not rec
                sents.append(rng.choice(pos_s if good else neg_s).format(**fmt))
                aspects.add(asp); polarity[asp] = 1 if good else -1
            r2 = rng.random()
            if r2 < .07:
                sents.insert(int(rng.integers(0, len(sents) + 1)), rng.choice(HYPOTHETICAL))
            elif r2 < .14 and not reacted:
                sents.append(rng.choice(NEGATED_REACTION))
            text = " ".join(sents)
            if incentivized:
                text += rng.choice(INCENTIVE)
            gold.append({"author_id": f"U{1000000 + u}", "product_id": pid,
                         "aspects": "|".join(sorted(aspects)), "personal_reaction": int(personal_reaction),
                         "polarity": json.dumps(polarity)})
            rating = int(np.clip(round(4.6 if rec else 2.2 + rng.normal(0, .7)), 1, 5))
            rows.append({
                "author_id": f"U{1000000 + u}", "rating": rating, "is_recommended": float(rec),
                "helpfulness": np.nan, "total_feedback_count": int(rng.integers(0, 20)),
                "total_neg_feedback_count": 0, "total_pos_feedback_count": 0,
                "submission_time": f"2023-{rng.integers(1, 13):02d}-{rng.integers(1, 28):02d}",
                "review_text": text, "review_title": "", "skin_tone": tone if rng.random() > .1 else np.nan,
                "eye_color": "brown", "skin_type": skin if rng.random() > .06 else np.nan,
                "hair_color": "black", "product_id": pid, "product_name": sk.loc[ci, "product_name"],
                "brand_name": sk.loc[ci, "brand_name"], "price_usd": sk.loc[ci, "price_usd"],
            })
    rdf = pd.DataFrame(rows)
    # per-product rating & review count, like the real file (these are leaky -> removed by M1)
    agg = rdf.groupby("product_id")["rating"].agg(["mean", "count"])
    pdf["rating"] = pdf["product_id"].map(agg["mean"]).round(4)
    pdf["reviews"] = pdf["product_id"].map(agg["count"])
    pdf.to_csv(out / "product_info.csv", index=False)
    for i, chunk in enumerate(np.array_split(np.arange(len(rdf)), 3)):
        rdf.iloc[chunk].to_csv(out / f"reviews_{i}.csv")

    pd.DataFrame(gold).to_csv(out / "review_gold.csv", index=False)
    truth = {"suitability_effects_logit": SUIT_EFFECTS, "reaction_relative_risk": REACTION_RR,
             "null_reaction_groups": NULL_GROUPS, "noisy_label_tones": sorted(NOISY_TONES),
             "n_products": int(len(sk)), "n_reviews": int(len(rdf)), "seed": seed,
             "notes": "Acne-prone users have a higher baseline breakout rate and buy acne treatments "
                      "(confounding by indication)."}
    (out / "simulation_truth.json").write_text(json.dumps(truth, indent=2))
    return out


def validate_against_truth(signals: pd.DataFrame, effects: pd.DataFrame, truth: dict) -> dict:
    """How well did SkinSense recover the planted effects?"""
    out = {}
    rr = truth["reaction_relative_risk"]
    s = signals[signals["skin_type"] != "all"]
    true_pos = {(g, st) for g, d in rr.items() for st, v in d.items() if v >= 1.8}
    true_null = {(g, st) for g in truth["null_reaction_groups"] for st in SKIN}
    flagged = {(r.group, r.skin_type) for r in s[s["signal"]].itertuples()}
    tested = {(r.group, r.skin_type) for r in s.itertuples()}
    tp = len(flagged & true_pos)
    out["reaction_signals"] = {
        "true_effects_tested": len(true_pos & tested), "recovered": tp,
        "recall": tp / max(len(true_pos & tested), 1),
        "false_signals_on_null_groups": len(flagged & true_null),
        "null_pairs_tested": len(true_null & tested),
    }
    if effects is not None and not effects.empty:
        se = truth["suitability_effects_logit"]
        pairs = [(g, st, se[g][st], effects.loc[g, st]) for g in se for st in SKIN
                 if g in effects.index and st in effects.columns and pd.notna(effects.loc[g, st])]
        if len(pairs) > 3:
            t, e = np.array([p[2] for p in pairs]), np.array([p[3] for p in pairs])
            out["suitability_effects"] = {
                "pairs": len(pairs),
                "spearman_true_vs_estimated": float(pd.Series(t).corr(pd.Series(e), method="spearman")),
                "sign_agreement_on_strong_effects": float(np.mean(np.sign(t[np.abs(t) >= .5]) ==
                                                                  np.sign(e[np.abs(t) >= .5]))),
            }
    return out


if __name__ == "__main__":
    import sys
    print(simulate(sys.argv[1] if len(sys.argv) > 1 else "data/simulated"))
