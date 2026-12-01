"""Plain-language skincare knowledge for the offline advisor: common skin concerns and how to use key actives.

General, non-diagnostic guidance written for non-experts. Each concern says what it often is, what usually
helps, what to avoid, and when to see a dermatologist. The advisor adds matching products from the catalogue
and, at most, one short review as a supplement.
"""
from __future__ import annotations

import re

# (keywords regex, title, answer paragraphs, Get-started concern for product picks, product type or None)
CONCERNS = [
    (r"(small|tiny|little|skin[- ]colou?red|flesh[- ]colou?red|uneven)\s+(white\s+)?(bumps?|pimples?|spots?)|"
     r"bumps? on (my )?(forehead|face|chin|cheeks?)|closed comedones?|whiteheads?|texture on (my )?forehead|"
     r"bumpy (skin|forehead)|rough bumps",
     "Small bumps (often clogged pores, called closed comedones)",
     ["Small, skin-coloured or whitish bumps, especially on the forehead, are very often **clogged pores "
      "(closed comedones, also called whiteheads)**. They form when oil and dead skin block a pore. They "
      "aren't usually red or painful like normal pimples.",
      "**What usually helps:**\n"
      "- A gentle cleanser twice a day, and after sweating.\n"
      "- **Salicylic acid (BHA)** 2–4 nights a week: it gets inside pores and clears them. Niacinamide can also help with oil.\n"
      "- A light, non-comedogenic (won't clog pores) moisturiser and sunscreen.\n"
      "- Give it 6–8 weeks; bumps clear slowly.",
      "**Check for triggers:** heavy creams or oils, hair oil or hair products on the forehead, fringes/bangs, "
      "helmets or caps, and sweat left on the skin.",
      "**Don't** squeeze or scrub them hard; that can cause marks.",
      "**See a dermatologist** if they are **itchy** and all look the same size (this can be a yeast-related "
      "condition that needs different treatment), if they spread, or if nothing helps after 2–3 months."],
     "Breakouts & acne", "Serum / treatment"),
    (r"itchy (bumps?|pimples?|acne|spots?)|fungal acne|malassezia|pityrosporum",
     "Itchy small bumps",
     ["Small, itchy bumps that all look alike, often on the forehead, chest or back and worse in heat and sweat, "
      "can be caused by yeast on the skin rather than normal acne. Ordinary acne products may not help them.",
      "**What usually helps:** shower and wash your face soon after sweating, wear breathable clothes, and avoid "
      "heavy oils on the area.",
      "**See a dermatologist** to confirm it, because it is treated differently from regular acne."],
     "Breakouts & acne", None),
    (r"blackheads?|black dots?|open comedones?|nose pores",
     "Blackheads",
     ["Blackheads are pores clogged with oil that turns dark when it meets air. They are not dirt.",
      "**What usually helps:** salicylic acid (BHA) a few times a week, niacinamide for oil control, and a clay "
      "mask once a week. Results take 4–8 weeks.",
      "**Avoid** harsh scrubs and pore strips used too often; they irritate and don't stop new blackheads."],
     "Oiliness & shine", "Serum / treatment"),
    (r"acne (marks?|scars?|spots?)|post[- ]acne|dark marks?|marks? (left|after)|pih\b",
     "Marks left after pimples",
     ["Flat dark or red marks after pimples usually fade on their own over months; the right ingredients speed it up.",
      "**What usually helps:** daily sunscreen (the most important step, because sun makes marks darker), plus "
      "vitamin C in the morning, and niacinamide, azelaic acid or alpha arbutin.",
      "Raised or pitted scars don't fade with products; a dermatologist can treat those."],
     "Dullness & dark spots", "Serum / treatment"),
    (r"pimples?|acne|breakouts?|zits?|breaking out|cystic|painful (bump|spot)",
     "Pimples and breakouts",
     ["Pimples happen when pores clog with oil and dead skin and bacteria cause inflammation.",
      "**What usually helps:**\n"
      "- A gentle cleanser, twice a day.\n"
      "- One acne active, used consistently: **salicylic acid** (clogged pores), **benzoyl peroxide** "
      "(red, inflamed pimples), **azelaic acid** or **niacinamide** (redness and marks). Start with one.\n"
      "- An oil-free moisturiser and daily sunscreen.\n"
      "- Give it 8–12 weeks.",
      "**Don't** pick or pop them; it leads to dark marks and scars.",
      "**See a dermatologist** for painful, deep or cystic acne, acne that leaves scars, or acne that doesn't "
      "improve after 3 months. Breakouts along the jawline that flare before your period may be hormonal and "
      "often need a doctor's treatment."],
     "Breakouts & acne", "Serum / treatment"),
    (r"pigment\w*|dark spots?|melasma|tan\b|tanning|uneven (skin )?tone|dull(ness)?",
     "Dark spots, tanning and uneven tone",
     ["Dark spots and tanning mostly come from sun exposure, old pimple marks or hormones.",
      "**What usually helps:** sunscreen every day (SPF 30+, reapply when outdoors), vitamin C, niacinamide, "
      "alpha arbutin, azelaic acid, and gentle exfoliation once or twice a week.",
      "Results take 8–12 weeks. Patches on both cheeks that get worse in the sun (melasma) are best treated with "
      "a dermatologist's help."],
     "Dullness & dark spots", "Serum / treatment"),
    (r"dark circles?|under[- ]eye|eye bags?|puff(y|iness)",
     "Dark circles and puffiness",
     ["Dark circles are often genetic or from thin under-eye skin; lack of sleep, allergies and rubbing the eyes "
      "make them worse. Puffiness is often fluid and is worse in the morning.",
      "**What can help a little:** an eye cream with caffeine (puffiness), vitamin C or niacinamide (darkness), "
      "sunscreen, enough sleep, and not rubbing your eyes. Products can improve them, but rarely remove them."],
     None, "Eye cream"),
    (r"dry (skin|patches)|flaky|flaking|peeling|tight(ness)?|rough (skin|patches)",
     "Dry, flaky skin",
     ["Dry skin lacks oil and water, so it feels tight and can flake.",
      "**What usually helps:** a gentle, non-foaming cleanser, a moisturiser with ceramides, glycerin or "
      "hyaluronic acid on damp skin, and fewer hot showers. Cut back on exfoliating acids until it calms down."],
     "Dryness & tightness", "Moisturiser"),
    (r"oily (skin|face)|greasy|shiny|shine|excess oil|sebum",
     "Oily skin",
     ["Oily skin makes more sebum, so it looks shiny and pores can clog.",
      "**What usually helps:** a gentle foaming cleanser twice a day, a light gel moisturiser (oily skin still "
      "needs one), niacinamide, salicylic acid a few times a week, and a matte or gel sunscreen. Over-washing "
      "makes it worse."],
     "Oiliness & shine", "Moisturiser"),
    (r"large pores?|big pores?|open pores?|visible pores?",
     "Large-looking pores",
     ["Pore size is mostly genetic, but pores look bigger when they are clogged or the skin is oily.",
      "**What usually helps:** salicylic acid, niacinamide, retinol at night, and sunscreen. These make pores "
      "look smaller; nothing closes them permanently."],
     "Oiliness & shine", "Serum / treatment"),
    (r"red(ness)?|sensitive|stinging|burning|irritat\w*",
     "Redness and sensitive skin",
     ["Redness and stinging usually mean the skin barrier is irritated, often from too many actives, fragrance or "
      "harsh cleansing.",
      "**What usually helps:** a very simple routine for 2–4 weeks: gentle cleanser, fragrance-free moisturiser "
      "with ceramides or centella, and a mineral sunscreen. Pause acids and retinol.",
      "**See a dermatologist** if redness is constant, comes with bumps on the cheeks and nose, or burns a lot."],
     "Redness & sensitivity", "Moisturiser"),
    (r"wrinkles?|fine lines?|ageing|aging|anti[- ]?age",
     "Fine lines and ageing",
     ["The best-proven steps are daily sunscreen (prevents most visible ageing) and a retinoid at night.",
      "Peptides, vitamin C and good moisturising also help the skin look smoother."],
     "Fine lines & ageing", "Serum / treatment"),
    (r"sunscreen|spf|sun ?block|sun protection|sunburn",
     "Sunscreen",
     ["Use a broad-spectrum sunscreen of SPF 30 or more every day, even indoors near windows.",
      "**How much:** about two finger-lengths for the face and neck. Reapply every 2–3 hours outdoors or after sweating.",
      "Oily skin: gel or matte sunscreens. Dry skin: cream sunscreens. Sensitive skin: mineral (zinc oxide) ones."],
     None, "Sunscreen"),
    (r"purg(e|ing)",
     "Purging vs breaking out",
     ["Purging is a short flare of small spots in your usual breakout areas when starting retinol or "
      "exfoliating acids; it settles within 4–6 weeks.",
      "If you break out in new areas, it burns, or it lasts longer than 6 weeks, the product probably doesn't "
      "suit you: stop it."],
     None, None),
    (r"routine order|which order|what order|order (of|to apply)|layer(ing)?",
     "Order to apply products",
     ["Thinnest to thickest: **cleanser → toner (optional) → serum/treatment → moisturiser → sunscreen** (morning).",
      "At night skip sunscreen. Use strong actives (retinol, acids) at night, one at a time."],
     None, None),
    (r"patch test",
     "Patch testing",
     ["Put a little of the new product on a small area (behind the ear or along the jaw) once a day for 3–5 days. "
      "If there's no itching, burning or bumps, you can start using it on your face."],
     None, None),
]

# how to use single actives: key -> (regex, title, answer)
ACTIVES = {
    "retinoid": (r"retin(ol|al|oid|aldehyde)|adapalene",
                 "Retinol",
                 ["Retinol helps with fine lines, uneven texture, breakouts and large-looking pores.",
                  "**How to start:**\n"
                  "- A low strength (0.1–0.3%) **at night**, 2–3 nights a week, a pea-sized amount for the whole face.\n"
                  "- Increase to every other night, then nightly, over 6–8 weeks if your skin is comfortable.\n"
                  "- Moisturise after it and use **sunscreen every morning**.",
                  "Some dryness or a little purging in the first weeks is normal. Don't combine it with exfoliating "
                  "acids on the same night.",
                  "**Avoid it** if you are pregnant or trying to conceive, and check with a doctor if you use "
                  "prescription skin treatments."]),
    "bha": (r"salicylic|\bbha\b",
            "Salicylic acid (BHA)",
            ["Salicylic acid unclogs pores, so it's good for blackheads, whiteheads and oily skin.",
             "**How to use:** 0.5–2% in a cleanser, toner or serum, 2–4 times a week to start (daily if your skin is "
             "fine with it). Use sunscreen in the day.",
             "Too much can dry the skin; cut back if it stings or peels."]),
    "aha": (r"glycolic|lactic acid|mandelic|\baha\b",
            "AHA exfoliating acids (glycolic, lactic, mandelic)",
            ["AHAs remove dead skin from the surface: good for dullness, rough texture and marks.",
             "**How to use:** 1–3 nights a week, not on the same night as retinol. Lactic and mandelic acid are "
             "gentler than glycolic. Always use sunscreen the next day."]),
    "vitamin_c": (r"vitamin c|ascorbic",
                  "Vitamin C",
                  ["Vitamin C brightens dull skin, fades dark spots and protects against sun and pollution damage.",
                   "**How to use:** a few drops in the **morning** after cleansing, then moisturiser and sunscreen. "
                   "Store it away from light; if it turns dark orange or brown it has gone off.",
                   "Can sting sensitive skin: start every other day."]),
    "niacinamide": (r"niacinamide",
                    "Niacinamide",
                    ["Niacinamide controls oil, calms redness, strengthens the skin barrier and evens out tone. It "
                     "suits almost every skin type.",
                     "**How to use:** morning and/or night, before moisturiser. 2–5% is enough for most people; very "
                     "high strengths (10%+) can cause redness in some."]),
    "benzoyl_peroxide": (r"benzoyl",
                         "Benzoyl peroxide",
                         ["Benzoyl peroxide kills acne bacteria, so it works well on red, inflamed pimples.",
                          "**How to use:** 2.5% is usually enough; start once a day as a short-contact wash or spot "
                          "treatment. It can dry the skin and bleach towels and pillowcases."]),
    "hyaluronic": (r"hyaluronic|\bha\b serum",
                   "Hyaluronic acid",
                   ["Hyaluronic acid hydrates the skin; it suits every skin type.",
                    "**How to use:** on slightly damp skin, then a moisturiser on top to seal it in."]),
    "azelaic": (r"azelaic",
                "Azelaic acid",
                ["Azelaic acid helps with breakouts, redness and dark marks, and is gentle enough for sensitive skin.",
                 "**How to use:** once or twice a day after cleansing; a mild tingle at first is normal."]),
}


REVIEW_WORDS = {   # a supporting review must mention one of these
    "Small bumps": ("bump", "whitehead", "clogged", "texture", "congest"),
    "Itchy small bumps": ("itch", "fungal"),
    "Blackheads": ("blackhead",), "Pimples and breakouts": ("breakout", "pimple", "acne"),
    "Marks left after pimples": ("mark", "scar", "spot"), "Dark spots": ("dark spot", "pigment", "tan", "brighter"),
    "Dark circles": ("dark circle", "under eye", "under-eye", "puff"), "Dry, flaky skin": ("dry", "flak"),
    "Oily skin": ("oily", "shine", "greasy"), "Large-looking pores": ("pore",),
    "Redness and sensitive skin": ("red", "sensitive", "calm"), "Fine lines and ageing": ("fine line", "wrinkle"),
    "Sunscreen": ("sunscreen", "white cast", "spf"),
}


def find_concern(text: str):
    t = text.lower()
    for rx, title, answer, concern, ptype in CONCERNS:
        if re.search(rx, t):
            words = next((v for k, v in REVIEW_WORDS.items() if title.startswith(k)), ())
            return {"title": title, "answer": answer, "concern": concern, "product_type": ptype, "keywords": words}
    return None


def find_active(text: str):
    t = text.lower()
    for key, (rx, title, answer) in ACTIVES.items():
        if re.search(rx, t):
            return {"key": key, "title": title, "answer": answer}
    return None


def age_from_text(text: str) -> int | None:
    m = re.search(r"\b(?:i'?m|i am|age|aged|i'm age)\s*(\d{2})\b|\b(\d{2})\s*(?:yo|y/o|years? old|yrs?)\b", text.lower())
    if not m:
        return None
    a = int(m.group(1) or m.group(2))
    return a if 10 <= a <= 90 else None
