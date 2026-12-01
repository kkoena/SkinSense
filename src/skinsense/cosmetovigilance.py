"""M4 - Cosmetovigilance: detecting ingredient-reaction signals in consumer reviews.

Pharmacovigilance methods applied to skincare reviews:
* Reaction flagging with negation ("no breakouts") and treatment cues ("cleared my acne").
* Purging (expected with retinoids/acids) separated from adverse breakouts.
* Disproportionality: crude ROR and PRR (with 95% CI).
* Confounding by indication: Mantel-Haenszel OR stratified by product category,
  so acne treatments are compared with other acne treatments.
* Multiple testing: Benjamini-Hochberg FDR.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy.stats import chi2

from . import config as C

NEGATORS = re.compile(
    r"\b(no|not|never|without|zero|none|nor|didn'?t|doesn'?t|don'?t|hasn'?t|haven'?t|"
    r"wasn'?t|isn'?t|won'?t|free of|any)\b|n't\b", re.I)
TREATMENT_CUES = re.compile(
    r"\b(help(s|ed)?|clear(s|ed|ing)?( up)?|reduc(e|es|ed|ing)|fight(s|ing)?|treat(s|ed|ing)?|"
    r"calm(s|ed|ing)?|heal(s|ed|ing)?|prevent(s|ed|ing)?|less|fewer|got rid|sooth(e|es|ed|ing)|"
    r"(great|good|perfect|amazing|works|bought it|use it) for|for my|prone to|"
    r"minimi[sz]e(s|d)?|fade(s|d)?|control(s|led)?)\b", re.I)
AFTER_CUES = re.compile(r"^\W*(\w+\W+){0,3}(went away|gone|disappeared|cleared|subsided)", re.I)
PURGE = re.compile(r"\bpurg(e|es|ed|ing)\b", re.I)
# hypothetical / second-hand statements are not personal experience reports
HYPOTHETICAL = re.compile(
    r"\b(if you|if your|might|can cause|can break|be careful|warning|heard|some people|people say|"
    r"reviews say|for some|in case|my (sister|friend|mom|mother|husband|wife|daughter|son|boyfriend|"
    r"girlfriend|roommate)|(she|he|they) (said|got|had))\b", re.I)


def load_lexicon(path=C.LOOKUPS / "reaction_lexicon.csv"):
    df = pd.read_csv(path)
    return [(re.compile(p, re.I), t) for p, t in zip(df["pattern"], df["reaction_type"])]


def flag_text(text: str, lexicon, window_words: int = 5) -> dict:
    """Return {reaction_type: True} for non-negated, non-treatment mentions + purging flag."""
    found: dict[str, bool] = {}
    if not isinstance(text, str) or not text:
        return found
    for sent in re.split(r"(?<=[.!?\n])\s+", text):
        if HYPOTHETICAL.search(sent):
            continue
        for rx, rtype in lexicon:
            for m in rx.finditer(sent):
                before = " ".join(sent[: m.start()].split()[-window_words:])
                after = sent[m.end(): m.end() + 40]
                if NEGATORS.search(before) or TREATMENT_CUES.search(before) or AFTER_CUES.search(after):
                    continue
                found[rtype] = True
    if PURGE.search(text):
        found["purging"] = True
        found.pop("breakout", None)   # breakouts described as purging are not adverse
    return found


REACTION_TYPES = ["breakout", "irritation", "allergy", "dryness", "purging"]


def flag_reviews(reviews: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Vectorised pre-filter (one combined regex) + detailed context check only on candidates."""
    lex = load_lexicon()
    any_rx = re.compile("|".join(f"(?:{rx.pattern})" for rx, _ in lex) + r"|\bpurg", re.I)
    texts = reviews[text_col].fillna("").astype(str).values
    out = np.zeros((len(texts), len(REACTION_TYPES)), dtype=np.int8)
    for i, t in enumerate(texts):
        if any_rx.search(t):
            f = flag_text(t, lex)
            for j, rt in enumerate(REACTION_TYPES):
                out[i, j] = bool(f.get(rt))
    df = pd.DataFrame(out, index=reviews.index, columns=[f"rx_{t}" for t in REACTION_TYPES])
    df["rx_adverse"] = df[[f"rx_{t}" for t in C.ADVERSE_REACTIONS]].max(axis=1)
    return df


def validation_sample(reviews: pd.DataFrame, flags: pd.DataFrame, n: int = 150,
                      seed: int = C.SEED) -> pd.DataFrame:
    """Half flagged, half unflagged reviews for manual labelling (fill `human_label`)."""
    pos = flags.index[flags["rx_adverse"] == 1]
    neg = flags.index[flags["rx_adverse"] == 0]
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(pos, min(n // 2, len(pos)), replace=False),
                          rng.choice(neg, min(n // 2, len(neg)), replace=False)])
    s = reviews.loc[idx, ["product_id", "skin_type", "text"]].copy()
    s["model_flag"] = flags.loc[idx, "rx_adverse"].values
    s["human_label"] = ""
    return s.sample(frac=1, random_state=seed)


def validation_scores(labelled: pd.DataFrame) -> dict:
    lab = labelled[labelled["human_label"].astype(str).isin(["0", "1"])]
    y, f = lab["human_label"].astype(int), lab["model_flag"].astype(int)
    tp = int(((y == 1) & (f == 1)).sum()); fp = int(((y == 0) & (f == 1)).sum())
    fn = int(((y == 1) & (f == 0)).sum())
    return {"n": int(len(lab)), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)}


# ----------------------------------------------------------------------------- statistics

def _ror_prr(a, b, c, d):
    a_, b_, c_, d_ = (x + 0.5 for x in (a, b, c, d)) if min(a, b, c, d) == 0 else (a, b, c, d)
    ror = (a_ * d_) / (b_ * c_)
    se = np.sqrt(1 / a_ + 1 / b_ + 1 / c_ + 1 / d_)
    prr = (a_ / (a_ + b_)) / (c_ / (c_ + d_))
    se_p = np.sqrt(max(1 / a_ - 1 / (a_ + b_) + 1 / c_ - 1 / (c_ + d_), 1e-12))
    return (ror, ror * np.exp(-1.96 * se), ror * np.exp(1.96 * se),
            prr, prr * np.exp(-1.96 * se_p), prr * np.exp(1.96 * se_p))


def mantel_haenszel(tables) -> tuple[float, float, float, float]:
    """MH pooled OR, Robins-Breslow-Greenland 95% CI and CMH p-value.
    tables: array-like (k, 4) of per-stratum (a, b, c, d)."""
    t = np.asarray(tables, dtype=float).reshape(-1, 4)
    n = t.sum(1)
    t, n = t[n >= 2], n[n >= 2]
    if len(t) == 0:
        return float("nan"), float("nan"), float("nan"), 1.0
    a, b, c, d = t.T
    r_, s_ = a * d / n, b * c / n
    p_, q_ = (a + d) / n, (b + c) / n
    R, S = r_.sum(), s_.sum()
    if R == 0 or S == 0:
        return float("nan"), float("nan"), float("nan"), 1.0
    var = (p_ * r_).sum() / (2 * R * R) + (p_ * s_ + q_ * r_).sum() / (2 * R * S) + (q_ * s_).sum() / (2 * S * S)
    se = np.sqrt(var)
    e = (a + b) * (a + c) / n
    v = (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    stat = (abs(a.sum() - e.sum()) - 0.5) ** 2 / v.sum() if v.sum() > 0 else 0.0
    or_mh = R / S
    return or_mh, or_mh * np.exp(-1.96 * se), or_mh * np.exp(1.96 * se), float(chi2.sf(stat, 1))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def signal_table(reviews: pd.DataFrame, flags: pd.DataFrame, product_features: pd.DataFrame,
                 products: pd.DataFrame, group_cols: list[str],
                 event: str = "rx_adverse", stratify_skin: bool = True) -> pd.DataFrame:
    """Disproportionality analysis for every function group (x skin type), fully vectorised:
    2x2 tables per category stratum come from one np.bincount per (group, skin type)."""
    ev = flags[event].values.astype(np.int64)
    col = C.STRATIFY_COL if C.STRATIFY_COL in products else "secondary_category"
    cat = reviews["product_id"].map(products[col]).fillna("unknown")
    cat_codes, _ = pd.factorize(cat)
    n_cat = int(cat_codes.max()) + 1
    skin = reviews["skin_type"].values
    pf = product_features.reindex(reviews["product_id"].values)
    masks = {"all": np.ones(len(reviews), bool)}
    if stratify_skin:
        masks = {st: skin == st for st in C.SKIN_TYPES} | masks
    rows = []
    for g in group_cols:
        exp = (pf[g].fillna(0).values > 0).astype(np.int64)
        key = cat_codes * 4 + (1 - exp) * 2 + (1 - ev)        # order: a=exp&ev, b=exp&~ev, c, d
        for st, m in masks.items():
            tabs = np.bincount(key[m], minlength=n_cat * 4).reshape(n_cat, 4)
            a, b, c, d = (int(x) for x in tabs.sum(0))
            if a + b == 0 or c + d == 0:
                continue
            ror, rl, rh, prr, pl, ph = _ror_prr(a, b, c, d)
            mh, ml, mhh, pval = mantel_haenszel(tabs)
            rows.append({"group": g.replace("fg__", ""), "skin_type": st,
                         "exposed_reports": a, "exposed_total": a + b,
                         "rate_exposed": a / (a + b), "rate_unexposed": c / (c + d),
                         "ROR": ror, "ROR_low": rl, "ROR_high": rh,
                         "PRR": prr, "PRR_low": pl, "PRR_high": ph,
                         "MH_OR_within_category": mh, "MH_low": ml, "MH_high": mhh,
                         "p_value": pval})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["q_value_BH"] = benjamini_hochberg(t["p_value"].fillna(1).values)
    t["signal"] = ((t["exposed_reports"] >= C.MIN_SIGNAL_REPORTS) & (t["MH_low"] > 1)
                   & (t["q_value_BH"] < C.FDR_ALPHA))
    t["protective"] = ((t["exposed_reports"] >= C.MIN_SIGNAL_REPORTS) & (t["MH_high"] < 1)
                       & (t["q_value_BH"] < C.FDR_ALPHA))
    t["confounding_shift"] = t["ROR"] / t["MH_OR_within_category"]
    return t.sort_values(["signal", "MH_OR_within_category"], ascending=[False, False]) \
        .reset_index(drop=True)


def product_risk(reviews: pd.DataFrame, flags: pd.DataFrame, products: pd.DataFrame,
                 prior_strength: float = 20.0) -> pd.DataFrame:
    """Smoothed adverse-reaction rate per product x skin type vs its category average."""
    df = reviews[["product_id", "skin_type"]].copy()
    df["event"] = flags["rx_adverse"].values
    df["category"] = df["product_id"].map(products["secondary_category"]).fillna("unknown")
    cat_rate = df.groupby(["category", "skin_type"])["event"].mean().rename("category_rate")
    g = df.groupby(["product_id", "skin_type", "category"])["event"].agg(["sum", "count"]).reset_index()
    g = g.join(cat_rate, on=["category", "skin_type"])
    g["reaction_rate"] = (g["sum"] + prior_strength * g["category_rate"]) / (g["count"] + prior_strength)
    g["relative_risk"] = g["reaction_rate"] / g["category_rate"].clip(lower=1e-4)
    g["risk_level"] = pd.cut(g["relative_risk"], [0, 1.25, 2.0, np.inf], labels=["low", "medium", "high"])
    return g.rename(columns={"sum": "reaction_reports", "count": "reviews"})


def evidence_snippets(reviews: pd.DataFrame, flags: pd.DataFrame, product_id: str,
                      skin_type: str | None = None, n: int = 3, max_len: int = 220) -> list[str]:
    m = (reviews["product_id"] == product_id) & (flags["rx_adverse"] == 1)
    if skin_type:
        m &= reviews["skin_type"] == skin_type
    return [t[:max_len] + ("…" if len(t) > max_len else "") for t in reviews.loc[m, "text"].head(n)]
