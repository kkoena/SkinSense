"""Review Intelligence NLP: aspect extraction and aspect-level sentiment from reviews.

Aspects: effectiveness, texture, application, value, duration, context, reaction.
* Rule baseline: transparent lexicons per aspect + sentence-level polarity with negation.
* Reaction aspect reuses the cosmetovigilance detector (negation, treatment cues,
  hypothetical / second-hand statements, purging), so it counts *personal* reactions only.
* ML model: TF-IDF (1-2 grams) + one-vs-rest logistic regression, trained on gold labels
  (simulated gold, or your manual annotations of real reviews).
* Evaluation: per-aspect precision / recall / F1 and macro-F1, rules vs ML.
* Aggregation: per-product aspect profile (mention rate, mean sentiment, example quotes).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from . import cosmetovigilance as CV

ASPECTS = ["effectiveness", "texture", "application", "value", "duration", "context", "reaction"]

ASPECT_RULES = {
    "effectiveness": r"\b(hydrat\w*|moisturi[sz]\w*|plump\w*|smooth\w*|glow\w*|bright\w*|fade[ds]?|dark spots?|"
                     r"oil(iness)? (under )?control|control\w* (my )?(oil|shine)|shine|results?|difference|works?|"
                     r"worked|did nothing|didn'?t (help|work|do much)|holy grail|clear(ed|s)? (up|my)|helped|"
                     r"nothing special|soft(er)?|dryness|oiliness|calm(ed|er)?|even(ed)? (my )?tone|no clogged)\b",
    "texture": r"\b(texture|sticky|tacky|greasy|heavy|lightweight|light ?weight|silky|watery|thick|thin|runny|"
               r"feels? like water|rich|slippery)\b",
    "application": r"\b(absorb\w*|spread\w*|pill(s|ed|ing)?|layers?( well)?|white cast|sinks? in|"
                   r"under (my )?(makeup|sunscreen|foundation))\b",
    "value": r"\b(price[ds]?|overpriced|pricey|expensive|cheap|worth|value|money|lasts?( months)?|"
             r"goes a long way|tiny size|budget|drugstore|packaging|splurge|dupe)\b",
    "duration": r"\b((\d+|a|one|two|three|four|five|six|few|several) (days?|weeks?|months?|years?)|immediately|"
                r"instantly|overnight|right away|at first|over time|long[- ]term|next morning|for an hour|"
                r"first (week|few)|the moment)\b",
    "context": r"\b(as someone with|(oily|dry|combination|normal|sensitive|acne[- ]prone) skin|routine|"
               r"after my|before my|paired? (it )?with|at night|in the morning|last step|my usual)\b",
}
_RULES = {a: re.compile(p, re.I) for a, p in ASPECT_RULES.items()}

POS = re.compile(r"\b(love\w*|great|amazing|holy grail|best|soft|plump\w*|hydrat\w*|smooth\w*|glow\w*|bright\w*|"
                 r"lightweight|silky|absorbs?|easily|well|worth|value|long way|faded|control|clear\w*|helped|"
                 r"gentle|works?|worked|repurchas\w*|difference|calm)\b", re.I)
NEG = re.compile(r"\b(sticky|greasy|heavy|pill\w*|white cast|overpriced|nothing|zero|no change|gave up|"
                 r"didn'?t|not worth|waste|harsh|broke|burn\w*|sting\w*|rash|itch\w*|irritat\w*|"
                 r"tiny size|hard to)\b", re.I)


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?\n])\s+", text or "") if s.strip()]


def sentence_polarity(sent: str) -> int:
    p, n = len(POS.findall(sent)), len(NEG.findall(sent))
    if re.search(r"\b(not|didn'?t|no)\b.{0,15}\b(greasy|sticky|heavy|irritat\w*|break\w*)", sent, re.I):
        p, n = p + 1, max(n - 1, 0)          # "not greasy at all" is praise
    return int(np.sign(p - n))


def rule_aspects(text: str, lexicon=None) -> tuple[set[str], dict[str, float]]:
    """Aspects mentioned in a review + mean sentiment per aspect (-1..1)."""
    found, pol = set(), {}
    for sent in split_sentences(text):
        hits = {a for a, rx in _RULES.items() if rx.search(sent)}
        if hits:
            sp = sentence_polarity(sent)
            for a in hits:
                pol.setdefault(a, []).append(sp)
            found |= hits
    if lexicon is not None:
        f = CV.flag_text(text, lexicon)
        if any(f.get(t) for t in ("breakout", "irritation", "allergy")):
            found.add("reaction"); pol["reaction"] = [-1]
    return found, {a: float(np.mean(v)) for a, v in pol.items()}


def extract(reviews: pd.DataFrame, text_col: str = "text", flags: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rule-based aspect extraction for every review. Pass precomputed cosmetovigilance `flags`
    to reuse the reaction detection instead of running it twice."""
    lex = None if flags is not None else CV.load_lexicon()
    rows = []
    for t in reviews[text_col].fillna("").astype(str).values:
        asp, pol = rule_aspects(t, lex)
        rows.append({**{f"asp_{a}": int(a in asp) for a in ASPECTS},
                     **{f"sent_{a}": pol.get(a, np.nan) for a in ASPECTS}})
    out = pd.DataFrame(rows, index=reviews.index)
    if flags is not None:
        out["asp_reaction"] = flags["rx_adverse"].values.astype(int)
        out["sent_reaction"] = np.where(out["asp_reaction"] == 1, -1.0, np.nan)
    return out


def quotes_table(reviews: pd.DataFrame, extracted: pd.DataFrame, per_product: int = 2,
                 max_len: int = 160) -> pd.DataFrame:
    """Precompute short example sentences per product x aspect (for the app and chat)."""
    rows = []
    for a in ASPECTS:
        hit = reviews.loc[extracted[f"asp_{a}"] == 1, ["product_id", "text"]]
        hit = hit.groupby("product_id").head(per_product)
        rx = _RULES.get(a)
        for pid, t in hit.itertuples(index=False):
            sents = split_sentences(t)
            sent = next((s for s in sents if rx is None or rx.search(s)), t)
            rows.append({"product_id": pid, "aspect": a, "quote": sent[:max_len]})
    return pd.DataFrame(rows, columns=["product_id", "aspect", "quote"])


class AspectClassifier:
    """TF-IDF + one-vs-rest logistic regression (multi-label)."""

    def __init__(self):
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.mlb = MultiLabelBinarizer(classes=ASPECTS)
        self.clf = OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"))

    def fit(self, texts, label_sets):
        Y = self.mlb.fit_transform(label_sets)
        self.clf.fit(self.vec.fit_transform(texts), Y)
        return self

    def predict(self, texts) -> np.ndarray:
        return self.clf.predict(self.vec.transform(texts))


def _prf(Y_true, Y_pred) -> pd.DataFrame:
    p, r, f, n = precision_recall_fscore_support(Y_true, Y_pred, zero_division=0)
    return pd.DataFrame({"aspect": ASPECTS, "precision": p, "recall": r, "f1": f, "support": n})


def evaluate(reviews: pd.DataFrame, gold: pd.DataFrame, extracted: pd.DataFrame,
             seed: int = 42) -> tuple[dict, AspectClassifier | None]:
    """gold: author_id, product_id, aspects ('a|b|c'), personal_reaction."""
    g = gold.drop_duplicates(["author_id", "product_id"])
    m = reviews[["author_id", "product_id", "text"]].reset_index().merge(g, on=["author_id", "product_id"])
    if m.empty:
        return {}, None
    m = m.set_index("index")
    labels = m["aspects"].fillna("").map(lambda s: [a for a in s.split("|") if a])
    mlb = MultiLabelBinarizer(classes=ASPECTS)
    Y = mlb.fit_transform(labels)
    rules = extracted.loc[m.index, [f"asp_{a}" for a in ASPECTS]].values
    out = {"n_reviews": int(len(m))}
    rt = _prf(Y, rules)
    out["rules"] = {"macro_f1": float(rt["f1"].mean()), "per_aspect": rt.round(3).to_dict("records")}
    # ML: train on a product-grouped half, test on the other half
    prods = m["product_id"].unique()
    rng = np.random.default_rng(seed)
    test_p = set(rng.choice(prods, len(prods) // 2, replace=False))
    te = m["product_id"].isin(test_p).values
    clf = AspectClassifier().fit(m.loc[~te, "text"], labels[~te])
    Yp = clf.predict(m.loc[te, "text"])
    mt = _prf(Y[te], Yp)
    out["ml_tfidf_logreg"] = {"macro_f1": float(mt["f1"].mean()), "per_aspect": mt.round(3).to_dict("records"),
                              "train_reviews": int((~te).sum()), "test_reviews": int(te.sum())}
    rt_te = _prf(Y[te], rules[te])
    out["rules_on_same_test"] = {"macro_f1": float(rt_te["f1"].mean())}
    # personal reaction detection vs gold
    yr, pr = m["personal_reaction"].astype(int).values, extracted.loc[m.index, "asp_reaction"].values
    tp = int(((yr == 1) & (pr == 1)).sum())
    out["reaction_detector"] = {"precision": tp / max(int(pr.sum()), 1), "recall": tp / max(int(yr.sum()), 1)}
    return out, clf


def product_profiles(reviews: pd.DataFrame, extracted: pd.DataFrame, min_reviews: int = 3) -> pd.DataFrame:
    """Per product: share of reviews mentioning each aspect and mean sentiment."""
    df = pd.concat([reviews[["product_id"]], extracted], axis=1)
    agg = {f"asp_{a}": "mean" for a in ASPECTS} | {f"sent_{a}": "mean" for a in ASPECTS}
    prof = df.groupby("product_id").agg(agg)
    prof["n_reviews"] = df.groupby("product_id").size()
    return prof[prof["n_reviews"] >= min_reviews].round(3)


def aspect_quotes(reviews: pd.DataFrame, extracted: pd.DataFrame, product_id: str, aspect: str,
                  n: int = 2, max_len: int = 160) -> list[str]:
    m = (reviews["product_id"] == product_id) & (extracted[f"asp_{aspect}"] == 1)
    out = []
    rx = _RULES.get(aspect)
    for t in reviews.loc[m, "text"].head(20):
        sent = next((s for s in split_sentences(t) if rx is None or rx.search(s)), t)
        if sent not in out:
            out.append(sent[:max_len])
        if len(out) >= n:
            break
    return out
