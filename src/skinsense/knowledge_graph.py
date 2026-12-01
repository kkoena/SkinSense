"""Ingredient Knowledge Graph (NetworkX).

Nodes:  product (P:), ingredient (I:), function group (F:), category (C:), reaction class (R:), skin profile (S:)
Edges:  CONTAINS (product->ingredient, attr: position, weight)
        HAS_FUNCTION (ingredient->function)
        BELONGS_TO_CATEGORY (product->category)
        ASSOCIATED_WITH_REACTION_REPORTS (function->reaction, attr per skin type: MH OR, q-value)
        PREFERENCE_ASSOCIATION (function->skin profile, attr: effect in percentage points)
        SIMILAR_TO (product<->product, attr: similarity)

Used for: explaining why two products are similar, ingredient look-ups for the chat advisor,
finding products that share a function, and graph coverage statistics.
All reaction and preference links are statistical associations, not causal claims.
"""
from __future__ import annotations

from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd

from . import config as C
from .data_prep import position_weight


def build(products: pd.DataFrame, ingredient_to_groups: dict, signals: pd.DataFrame,
          group_effects: pd.DataFrame | None, recommender=None, top_similar: int = 5) -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    for st in C.SKIN_TYPES:
        G.add_node(f"S:{st}", type="skin_profile", label=st)
    for pid, r in products.iterrows():
        G.add_node(f"P:{pid}", type="product", label=str(r.get("product_name", pid)),
                   brand=r.get("brand_name"), price_inr=float(r.get("price_inr", np.nan)))
        cat = r.get("secondary_category", "unknown")
        G.add_node(f"C:{cat}", type="category", label=cat)
        G.add_edge(f"P:{pid}", f"C:{cat}", rel="BELONGS_TO_CATEGORY")
        for rank, ing in enumerate(r["inci"], start=1):
            if f"I:{ing}" not in G:
                G.add_node(f"I:{ing}", type="ingredient", label=ing)
                for g in ingredient_to_groups.get(ing, ()):
                    G.add_node(f"F:{g}", type="function", label=g)
                    G.add_edge(f"I:{ing}", f"F:{g}", rel="HAS_FUNCTION")
            G.add_edge(f"P:{pid}", f"I:{ing}", rel="CONTAINS", position=rank, weight=position_weight(rank))
    if signals is not None and len(signals):
        for r in signals[signals["signal"]].itertuples():
            G.add_node(f"F:{r.group}", type="function", label=r.group)
            G.add_node("R:adverse_reaction_reports", type="reaction", label="adverse reaction reports")
            G.add_edge(f"F:{r.group}", "R:adverse_reaction_reports", rel="ASSOCIATED_WITH_REACTION_REPORTS",
                       skin_type=r.skin_type, mh_or=round(float(r.MH_OR_within_category), 2),
                       q=float(r.q_value_BH))
    if group_effects is not None and not group_effects.empty:
        for g, row in group_effects.iterrows():
            for st, v in row.items():
                if pd.notna(v) and abs(v) >= 1.0:
                    G.add_edge(f"F:{g}", f"S:{st}", rel="PREFERENCE_ASSOCIATION", effect_pp=round(float(v), 1))
    if recommender is not None:
        ids, M = recommender.ids, recommender.content
        for i, pid in enumerate(ids):
            for j in np.argsort(-M[i])[:top_similar]:
                G.add_edge(f"P:{pid}", f"P:{ids[j]}", rel="SIMILAR_TO", similarity=round(float(M[i, j]), 3))
    return G


class KnowledgeGraph:
    def __init__(self, G: nx.MultiDiGraph):
        self.G = G

    def _out(self, node, rel):
        return [(v, d) for _, v, d in self.G.out_edges(node, data=True) if d["rel"] == rel]

    def _in(self, node, rel):
        return [(u, d) for u, _, d in self.G.in_edges(node, data=True) if d["rel"] == rel]

    def ingredients(self, pid):
        return {v[2:]: d["position"] for v, d in self._out(f"P:{pid}", "CONTAINS")}

    def functions_of_ingredient(self, ing):
        return [v[2:] for v, _ in self._out(f"I:{ing}", "HAS_FUNCTION")]

    def functions(self, pid):
        return sorted({f for ing in self.ingredients(pid) for f in self.functions_of_ingredient(ing)})

    def explain_similarity(self, p1: str, p2: str, top: int = 8) -> dict:
        a, b = self.ingredients(p1), self.ingredients(p2)
        shared = sorted(set(a) & set(b), key=lambda i: a[i] + b[i])
        fa, fb = set(self.functions(p1)), set(self.functions(p2))
        sim = [d["similarity"] for v, d in self._out(f"P:{p1}", "SIMILAR_TO") if v == f"P:{p2}"]
        return {"shared_ingredients": shared[:top], "n_shared_ingredients": len(shared),
                "ingredient_jaccard": round(len(shared) / max(len(set(a) | set(b)), 1), 3),
                "shared_functions": sorted(fa & fb), "only_in_first": sorted(fa - fb),
                "only_in_second": sorted(fb - fa), "graph_similarity": sim[0] if sim else None}

    def ingredient_info(self, name: str) -> dict:
        name = name.lower().strip()
        node = f"I:{name}"
        if node not in self.G:
            cands = [n[2:] for n in self.G if n.startswith("I:") and name in n]
            if not cands:
                return {"error": f"Ingredient '{name}' not found"}
            name = min(cands, key=len); node = f"I:{name}"
        prods = [u[2:] for u, _ in self._in(node, "CONTAINS")]
        funcs = self.functions_of_ingredient(name)
        cats = Counter(next((v[2:] for v, _ in self._out(f"P:{p}", "BELONGS_TO_CATEGORY")), None) for p in prods)
        reactions, prefs = [], []
        for f in funcs:
            for v, d in self._out(f"F:{f}", "ASSOCIATED_WITH_REACTION_REPORTS"):
                reactions.append({"function": f, "skin_type": d["skin_type"], "mh_or": d["mh_or"]})
            for v, d in self._out(f"F:{f}", "PREFERENCE_ASSOCIATION"):
                prefs.append({"function": f, "skin_type": v[2:], "effect_pp": d["effect_pp"]})
        return {"ingredient": name, "functions": funcs, "n_products": len(prods),
                "top_categories": dict(cats.most_common(4)), "reaction_associations": reactions,
                "preference_associations": prefs, "example_products": prods[:5],
                "note": "Associations from review statistics, not proof of cause."}

    def products_with_function(self, function: str, category: str | None = None) -> list[str]:
        out = set()
        for ing, _ in self._in(f"F:{function}", "HAS_FUNCTION"):
            for p, _ in self._in(ing, "CONTAINS"):
                if category is None or any(v == f"C:{category}" for v, _ in self._out(p, "BELONGS_TO_CATEGORY")):
                    out.add(p[2:])
        return sorted(out)

    def stats(self) -> dict:
        types = Counter(d["type"] for _, d in self.G.nodes(data=True))
        rels = Counter(d["rel"] for _, _, d in self.G.edges(data=True))
        prods = [n for n, d in self.G.nodes(data=True) if d["type"] == "product"]
        with_fn = sum(bool(self.functions(p[2:])) for p in prods)
        contains = [(u, v) for u, v, d in self.G.edges(data=True) if d["rel"] == "CONTAINS"]
        mapped = sum(bool(self._out(v, "HAS_FUNCTION")) for _, v in contains)
        return {"nodes": dict(types), "edges": dict(rels),
                "products_with_any_function_pct": round(100 * with_fn / max(len(prods), 1), 1),
                "ingredient_occurrences_mapped_pct": round(100 * mapped / max(len(contains), 1), 1)}

    def similar_same_category_rate(self) -> float:
        """Retrieval sanity check: share of SIMILAR_TO neighbours in the same category."""
        same = tot = 0
        for u, v, d in self.G.edges(data=True):
            if d["rel"] == "SIMILAR_TO":
                cu = next((x for x, _ in self._out(u, "BELONGS_TO_CATEGORY")), None)
                cv = next((x for x, _ in self._out(v, "BELONGS_TO_CATEGORY")), None)
                same += cu == cv; tot += 1
        return round(same / max(tot, 1), 3)
