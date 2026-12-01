"""M5 - Dupe recommender (hybrid content + co-liked) with leave-one-out evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from . import config as C


class DupeRecommender:
    def __init__(self, product_features: pd.DataFrame, products: pd.DataFrame,
                 content_cols: list[str], weights=C.HYBRID_WEIGHTS):
        self.ids = np.array(product_features.index)
        self.pos = {p: i for i, p in enumerate(self.ids)}
        self.products = products.reindex(self.ids)
        V = product_features[content_cols].values.astype(np.float32)
        # IDF weighting: ubiquitous ingredients (water, glycerin...) say little about a dupe
        df = (V > 0).sum(0)
        idf = np.log((1 + len(V)) / (1 + df)) + 1
        V = normalize(V * idf)
        self.content = (V @ V.T).astype(np.float32)
        np.fill_diagonal(self.content, 0)
        self.colike = np.zeros_like(self.content)
        self.popularity = np.zeros(len(self.ids), np.float32)
        self.pop_norm = np.zeros(len(self.ids), np.float32)
        self.w = weights

    def fit_colike(self, interactions: pd.DataFrame) -> "DupeRecommender":
        liked = interactions[(interactions["is_recommended"] == 1)
                             & interactions["product_id"].isin(self.pos)]
        liked = liked.drop_duplicates(["author_id", "product_id"])
        users = {u: i for i, u in enumerate(liked["author_id"].unique())}
        M = sparse.csr_matrix((np.ones(len(liked), np.float32),
                               (liked["author_id"].map(users).values,
                                liked["product_id"].map(self.pos).values)),
                              shape=(len(users), len(self.ids)))
        co = (M.T @ M).toarray().astype(np.float32)
        counts = np.diag(co).copy()
        self.popularity = counts
        self.pop_norm = np.log1p(counts) / max(np.log1p(counts).max(), 1e-9)
        denom = np.sqrt(np.outer(counts, counts)) + 1e-9
        co = co / denom
        np.fill_diagonal(co, 0)
        self.colike = co
        return self

    def scores(self, product_id: str, method: str = "hybrid") -> np.ndarray:
        i = self.pos[product_id]
        if method == "content":
            return self.content[i].copy()
        if method == "colike":
            return self.colike[i].copy()
        if method == "popularity":
            return self.popularity.astype(float).copy()
        cl = self.colike[i]
        cl = cl / cl.max() if cl.max() > 0 else cl
        wc, wl, wp = self.w
        return wc * self.content[i] + wl * cl + wp * self.pop_norm

    def find_dupes(self, product_id: str, k: int = 3, cheaper_only: bool = True,
                   same_category: bool = True, exclude: set | None = None,
                   suitability=None, min_suitability: float = 0.0) -> pd.DataFrame:
        """suitability: optional callable(product_id) -> p_suitable (already skin-type aware)."""
        s = self.scores(product_id)
        base = self.products.loc[product_id]
        cand = pd.DataFrame({"product_id": self.ids, "similarity": s,
                             "price_inr": self.products["price_inr"].values,
                             "category": self.products["secondary_category"].values,
                             "product_name": self.products.get("product_name", pd.Series(self.ids)).values,
                             "brand_name": self.products["brand_name"].values})
        cand = cand[cand["product_id"] != product_id]
        if same_category:
            cand = cand[cand["category"] == base["secondary_category"]]
        if cheaper_only:
            cand = cand[cand["price_inr"] < base["price_inr"]]
        if exclude:
            cand = cand[~cand["product_id"].isin(exclude)]
        cand = cand.sort_values("similarity", ascending=False).head(k * 5)
        if suitability is not None:
            cand["p_suitable"] = cand["product_id"].map(suitability)
            cand = cand[cand["p_suitable"] >= min_suitability]
        cand["saves_inr"] = base["price_inr"] - cand["price_inr"]
        return cand.head(k).reset_index(drop=True)


def evaluate_loo(products_features: pd.DataFrame, products: pd.DataFrame, content_cols: list[str],
                 interactions: pd.DataFrame, k: int = C.TOP_K, max_users: int = 4000,
                 seed: int = C.SEED) -> tuple[pd.DataFrame, tuple]:
    """Leave-one-out: for users with >=2 liked products, hide one liked product, query with
    another one, and check whether the hidden product is ranked in the top-k.
    Hybrid weights are tuned on half of the users and reported on the other half."""
    rng = np.random.default_rng(seed)
    liked = interactions[(interactions["is_recommended"] == 1)
                         & interactions["product_id"].isin(products_features.index)] \
        .drop_duplicates(["author_id", "product_id"])
    multi = liked.groupby("author_id")["product_id"].apply(list)
    multi = multi[multi.str.len() >= 2]
    if len(multi) == 0:
        return pd.DataFrame(), C.HYBRID_WEIGHTS
    users = rng.choice(multi.index, min(max_users, len(multi)), replace=False)
    held, queries = {}, {}
    for u in users:
        items = list(multi[u]); rng.shuffle(items)
        held[u], queries[u] = items[0], items[1]
    hold_pairs = set(held.items())
    keys = list(zip(liked["author_id"], liked["product_id"]))
    train = liked[[kp not in hold_pairs for kp in keys]]
    rec = DupeRecommender(products_features, products, content_cols).fit_colike(train)
    q_idx = np.array([rec.pos[queries[u]] for u in users])
    h_idx = np.array([rec.pos[held[u]] for u in users])

    content = rec.content[q_idx]
    cl = rec.colike[q_idx]
    cl = cl / np.maximum(cl.max(1, keepdims=True), 1e-9)
    pop = np.broadcast_to(rec.pop_norm, content.shape)

    def metrics(S, rows):
        S = S[rows].copy()
        S[np.arange(len(rows)), q_idx[rows]] = -np.inf
        target = S[np.arange(len(rows)), h_idx[rows]][:, None]
        rank = (S > target).sum(1) + 1
        return float((rank <= k).mean()), float(np.where(rank <= k, 1 / np.log2(rank + 1), 0).mean())

    half = len(users) // 2
    tune, test = np.arange(half), np.arange(half, len(users))
    best_w, best_hit = C.HYBRID_WEIGHTS, -1.0
    grid = [(wc, wl, round(1 - wc - wl, 2)) for wc in np.arange(0, 1.01, .1)
            for wl in np.arange(0, 1.01 - wc, .1)]
    for wc, wl, wp in grid:
        hit, _ = metrics(wc * content + wl * cl + wp * pop, tune)
        if hit > best_hit:
            best_hit, best_w = hit, (round(float(wc), 2), round(float(wl), 2), round(float(wp), 2))
    rows = []
    rand = rng.random(content.shape)
    for name, S in [("random", rand), ("popularity", pop.copy()), ("content (ingredients)", content),
                    ("co-liked", cl), ("hybrid default", sum(w * m for w, m in zip(C.HYBRID_WEIGHTS, (content, cl, pop)))),
                    (f"hybrid tuned {best_w}", sum(w * m for w, m in zip(best_w, (content, cl, pop))))]:
        hit, ndcg = metrics(S, test)
        rows.append({"method": name, f"hit@{k}": hit, f"ndcg@{k}": ndcg, "test_users": len(test)})
    return pd.DataFrame(rows), best_w


def cluster_products(product_features: pd.DataFrame, group_cols: list[str],
                     ks=range(4, 11), seed: int = C.SEED) -> tuple[pd.Series, pd.DataFrame, dict]:
    X = product_features[group_cols].values
    best = (None, -1, None)
    scores = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        s = silhouette_score(X, km.labels_, sample_size=min(3000, len(X)), random_state=seed)
        scores[k] = float(s)
        if s > best[1]:
            best = (k, s, km)
    k, s, km = best
    labels = pd.Series(km.labels_, index=product_features.index, name="cluster")
    centers = pd.DataFrame(km.cluster_centers_, columns=[c.replace("fg__", "") for c in group_cols])
    names = {i: " + ".join(centers.loc[i].nlargest(3).index) for i in centers.index}
    return labels, centers, {"best_k": k, "silhouette": float(s), "silhouette_by_k": scores,
                             "cluster_names": names}
