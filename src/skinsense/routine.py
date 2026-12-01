"""M5b - Routine conflict checker (rule-based)."""
from __future__ import annotations

from itertools import combinations

import pandas as pd

from . import config as C

EXFOLIANTS = {"aha", "bha", "pha", "retinoid", "enzyme_exfoliant", "benzoyl_peroxide"}


def load_rules(path=C.LOOKUPS / "conflict_rules.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def product_groups(product_features: pd.DataFrame, product_id: str) -> set[str]:
    row = product_features.loc[product_id]
    return {c[4:] for c in row.index if c.startswith("fg__") and row[c] > 0}


def check_routine(product_ids: list[str], product_features: pd.DataFrame,
                  products: pd.DataFrame | None = None, sensitive: bool = False) -> list[dict]:
    rules = load_rules()
    groups = {p: product_groups(product_features, p) for p in product_ids if p in product_features.index}
    name = (lambda p: products.loc[p, "product_name"]) if products is not None and \
        "product_name" in products else (lambda p: p)
    issues = []
    for p1, p2 in combinations(groups, 2):
        for _, r in rules.iterrows():
            a, b = r["group_a"], r["group_b"]
            if (a in groups[p1] and b in groups[p2]) or (b in groups[p1] and a in groups[p2]):
                sev = r["severity"]
                if sensitive and sev == "low":
                    sev = "medium"
                issues.append({"products": [name(p1), name(p2)], "conflict": f"{a} + {b}",
                               "severity": sev, "reason": r["reason"], "suggestion": r["suggestion"]})
    exf = [p for p, g in groups.items() if g & EXFOLIANTS]
    if len(exf) >= (2 if sensitive else 3):
        issues.append({"products": [name(p) for p in exf], "conflict": "too many exfoliating actives",
                       "severity": "high" if sensitive else "medium",
                       "reason": f"{len(exf)} products contain exfoliating actives",
                       "suggestion": "Keep one exfoliating product per routine and alternate the rest"})
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(issues, key=lambda i: order.get(i["severity"], 3))


INGREDIENT_WORDS = {
    "retinoid": r"retin(ol|al|oid|aldehyde|yl)|adapalene|tretinoin",
    "aha": r"\baha\b|glycolic|lactic acid|mandelic",
    "bha": r"\bbha\b|salicylic",
    "pha": r"\bpha\b|gluconolactone",
    "vitamin_c": r"vitamin c|ascorbic|ascorbyl",
    "benzoyl_peroxide": r"benzoyl",
    "niacinamide": r"niacinamide",
}


def groups_in_text(text: str) -> list[str]:
    import re
    t = text.lower()
    return [g for g, rx in INGREDIENT_WORDS.items() if re.search(rx, t)]


def check_ingredient_combo(groups: list[str], sensitive: bool = False) -> list[dict]:
    """Conflicts between ingredient groups named directly (e.g. 'retinol with AHA')."""
    rules = load_rules()
    out = []
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            m = rules[((rules.group_a == a) & (rules.group_b == b)) | ((rules.group_a == b) & (rules.group_b == a))]
            for _, r in m.iterrows():
                sev = "medium" if sensitive and r["severity"] == "low" else r["severity"]
                out.append({"conflict": f"{a} + {b}", "severity": sev, "reason": r["reason"],
                            "suggestion": r["suggestion"]})
    return out


def screen_routine(product_ids: list[str], product_features: pd.DataFrame, products: pd.DataFrame | None = None,
                   reported_discomfort: bool = False) -> dict:
    """Routine overload screening: a simplification aid, not a medical assessment."""
    groups = {p: product_groups(product_features, p) for p in product_ids if p in product_features.index}
    actives = {"retinoid", "aha", "bha", "pha", "vitamin_c", "benzoyl_peroxide", "azelaic_acid",
               "niacinamide", "enzyme_exfoliant", "sulfur"}
    active_products = [p for p, g in groups.items() if g & actives]
    exf_products = [p for p, g in groups.items() if g & EXFOLIANTS]
    from collections import Counter
    repeats = {g: n for g, n in Counter(g for gs in groups.values() for g in gs & actives).items() if n >= 2}
    notes = []
    if len(groups) > 6:
        notes.append(f"{len(groups)} steps: long routines are harder to stick to; consider simplifying.")
    if len(exf_products) >= 2:
        notes.append(f"{len(exf_products)} products contain exfoliating ingredients; overlapping exfoliation "
                     "is a common reason routines feel harsh.")
    for g, n in repeats.items():
        notes.append(f"{g.replace('_', ' ')} appears in {n} products; one source is usually enough.")
    if reported_discomfort and active_products:
        notes.append("You reported discomfort: pausing the newest active product and checking with a "
                     "dermatologist is a sensible first step.")
    level = "simple" if not notes else ("review suggested" if len(notes) <= 2 else "consider simplifying")
    return {"steps": len(groups), "active_products": len(active_products),
            "exfoliating_products": len(exf_products), "repeated_actives": repeats,
            "level": level, "notes": notes,
            "disclaimer": "Screening aid for simplifying routines, not a medical assessment."}
