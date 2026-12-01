"""Review evidence retrieval for the chat advisor (RAG).

Uses sentence-transformers + FAISS when installed, otherwise falls back to TF-IDF
nearest neighbours so the app still works on a laptop.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class EvidenceIndex:
    def __init__(self, corpus: pd.DataFrame, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.corpus = corpus.reset_index(drop=True)
        texts = self.corpus["text"].fillna("").tolist()
        import os
        try:
            # the neural encoder embeds every review on the CPU, which takes minutes; only on request
            if os.environ.get("SKINSENSE_SEMANTIC_SEARCH") != "1":
                raise ImportError
            import faiss
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(model_name)
            emb = self.encoder.encode(texts, batch_size=256, normalize_embeddings=True,
                                      show_progress_bar=False).astype(np.float32)
            self.index = faiss.IndexFlatIP(emb.shape[1]); self.index.add(emb)
            self.backend = "faiss+minilm"
        except ImportError:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50_000,
                                       stop_words="english", dtype=np.float32)
            self.mat = self.vec.fit_transform(texts)
            self.backend = "tfidf"

    def search(self, query: str, k: int = 4, product_id: str | None = None) -> list[dict]:
        pool = self.corpus.index if product_id is None else \
            self.corpus.index[self.corpus["product_id"] == product_id]
        if len(pool) == 0:
            return []
        if self.backend == "tfidf":
            sims = (self.mat[pool] @ self.vec.transform([query]).T).toarray().ravel()
        else:
            q = self.encoder.encode([query], normalize_embeddings=True).astype(np.float32)
            if product_id is None:
                D, I = self.index.search(q, k)
                return [self._row(i, d) for i, d in zip(I[0], D[0]) if i >= 0]
            sims = np.array([self.index.reconstruct(int(i)) for i in pool]) @ q[0]
        top = np.argsort(-sims)[:k]
        return [self._row(pool[i], sims[i]) for i in top if sims[i] > 0]

    def _row(self, i, score) -> dict:
        r = self.corpus.loc[int(i)]
        return {"product_id": r["product_id"], "skin_type": r.get("skin_type"),
                "text": str(r["text"])[:300], "score": round(float(score), 3)}
