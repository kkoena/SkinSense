"""Personalized Feedback Learning: Bayesian preference updating over ingredient function groups.

The user rates products they tried:
    worked well (+1) · no noticeable experience (0) · didn't meet my preference (-1)
    · reported discomfort (-1.5, a subjective report, never treated as a diagnosis)

Model: Bayesian linear regression on the product's function-group vector x (normalised),
    prior w ~ N(0, tau^2 I), y = w.x + noise(sigma^2)
    posterior: S = (I/tau^2 + X'X/sigma^2)^-1,  m = S X'y / sigma^2
Personal score = sigmoid( logit(P_general) + m.x ), shrunk towards the general model when evidence is thin.
Users can inspect the learned weights, undo feedback or reset the profile.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C

FEEDBACK_VALUES = {"worked": 1.0, "neutral": 0.0, "didnt_meet": -1.0, "discomfort": -1.5}
FEEDBACK_LABELS = {"worked": "Worked well for me", "neutral": "No noticeable experience",
                   "didnt_meet": "Didn't meet my preference", "discomfort": "Reported discomfort / irritation"}


def group_matrix(product_features: pd.DataFrame) -> pd.DataFrame:
    G = (product_features[[c for c in product_features.columns if c.startswith("fg__")]] > 0).astype(float)
    G.columns = [c[4:] for c in G.columns]
    norm = np.sqrt(G.sum(axis=1).clip(lower=1))
    return G.div(norm, axis=0)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


@dataclass
class PreferenceProfile:
    groups: list[str]
    tau: float = 0.8
    sigma: float = 0.6
    feedback: list[tuple[str, str]] = field(default_factory=list)   # (product_id, kind)

    def add(self, product_id: str, kind: str):
        assert kind in FEEDBACK_VALUES, kind
        self.feedback = [f for f in self.feedback if f[0] != product_id] + [(product_id, kind)]

    def remove(self, product_id: str):
        self.feedback = [f for f in self.feedback if f[0] != product_id]

    def reset(self):
        self.feedback = []

    def posterior(self, G: pd.DataFrame):
        k = len(self.groups)
        fb = [(p, v) for p, v in self.feedback if p in G.index]
        if not fb:
            return np.zeros(k), np.eye(k) * self.tau ** 2
        X = G.loc[[p for p, _ in fb], self.groups].values
        y = np.array([FEEDBACK_VALUES[v] for _, v in fb])
        S = np.linalg.inv(np.eye(k) / self.tau ** 2 + X.T @ X / self.sigma ** 2)
        m = S @ X.T @ y / self.sigma ** 2
        return m, S

    def weights(self, G: pd.DataFrame) -> pd.DataFrame:
        m, S = self.posterior(G)
        return (pd.DataFrame({"group": self.groups, "weight": m, "uncertainty": np.sqrt(np.diag(S))})
                .assign(abs_w=lambda d: d["weight"].abs()).sort_values("abs_w", ascending=False)
                .drop(columns="abs_w").reset_index(drop=True))

    def shift(self, G: pd.DataFrame) -> pd.Series:
        """Logit-scale personal shift for every product."""
        m, _ = self.posterior(G)
        return pd.Series(G[self.groups].values @ m, index=G.index)

    def personalize(self, p_general: pd.Series, G: pd.DataFrame) -> pd.Series:
        sh = self.shift(G).reindex(p_general.index).fillna(0)
        return pd.Series(1 / (1 + np.exp(-(_logit(p_general.values) + sh.values))), index=p_general.index)


# ----------------------------------------------------------------------------- offline evaluation

def _ndcg_at_k(scores: np.ndarray, true_util: np.ndarray, k: int = 10) -> float:
    rel = np.zeros_like(true_util)
    top_true = np.argsort(-true_util)[:k]
    rel[top_true] = np.linspace(1, 0.1, k)            # graded relevance for the truly best k
    order = np.argsort(-scores)[:k]
    dcg = (rel[order] / np.log2(np.arange(2, k + 2))).sum()
    ideal = (np.sort(rel)[::-1][:k] / np.log2(np.arange(2, k + 2))).sum()
    return float(dcg / ideal) if ideal > 0 else 0.0


def simulate_feedback_study(suitability: pd.DataFrame, product_features: pd.DataFrame, n_users: int = 300,
                            budgets=(0, 3, 5, 10, 20), k: int = 10, seed: int = C.SEED) -> pd.DataFrame:
    """Each simulated user has hidden personal preferences on 2-4 function groups. They try products
    from their current ranking, give noisy feedback, and we measure NDCG@k against their true utility."""
    rng = np.random.default_rng(seed)
    G = group_matrix(product_features)
    groups = [g for g in G.columns if (G[g] > 0).sum() >= 20]
    rows = []
    for _ in range(n_users):
        skin = rng.choice(C.SKIN_TYPES)
        p_gen = suitability[suitability["skin_type"] == skin].set_index("product_id")["p_suitable"] \
            .reindex(G.index).fillna(0.5)
        true_w = np.zeros(len(groups))
        idx = rng.choice(len(groups), int(rng.integers(2, 5)), replace=False)
        true_w[idx] = rng.choice([-1.5, -1.0, 1.0, 1.5], len(idx))
        true_util = _logit(p_gen.values) + G[groups].values @ true_w
        prof = PreferenceProfile(groups)
        tried = set()
        for b in range(max(budgets) + 1):
            if b in budgets:
                score = prof.personalize(p_gen, G).values
                rows.append({"feedback_items": b, "ndcg@10": _ndcg_at_k(score, true_util, k),
                             "general_ndcg@10": _ndcg_at_k(p_gen.values, true_util, k)})
            # user tries the best not-yet-tried product from current personal ranking (with exploration)
            score = prof.personalize(p_gen, G)
            pool = [p for p in score.sort_values(ascending=False).index[:60] if p not in tried]
            pid = pool[0] if rng.random() > .3 else pool[int(rng.integers(len(pool)))]
            tried.add(pid)
            personal = G.loc[pid, groups].values @ true_w + rng.normal(0, 0.4)
            kind = ("discomfort" if personal < -1.2 else "didnt_meet" if personal < -0.3
                    else "worked" if personal > 0.3 else "neutral")
            prof.add(pid, kind)
    df = pd.DataFrame(rows)
    return df.groupby("feedback_items").mean().round(4).reset_index()
