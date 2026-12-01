"""Routine Optimizer: constraint-based routine selection.

Choose a set of products that maximises total utility
    u_i = P(preference match) - 0.5 - risk penalty - uncertainty penalty (+ personal feedback shift)
subject to
    * total cost <= budget (products already owned cost 0)
    * number of steps <= max_steps
    * at least one product from every required category
    * at most `max_per_category` products per category (no redundant steps)
    * no product containing an excluded ingredient group (user avoidances)
    * no pair of products with a high-severity ingredient conflict (medium too for sensitive skin)
    * at most 1 (sensitive) or 2 exfoliating products

Solved exactly as a 0-1 integer program (scipy MILP / HiGHS) and compared with a greedy heuristic
and a popularity baseline. This is preference optimisation, not medical advice.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from . import config as C
from .routine import EXFOLIANTS, load_rules

ROUTINE_ORDER = ["Cleansers", "Toners", "Treatments", "Eye Care", "Moisturizers", "Sunscreen", "Masks"]
PM_ONLY = {"retinoid", "aha", "bha", "pha"}
AM_PREFERRED = {"vitamin_c"}


@dataclass
class RoutineRequest:
    skin_type: str
    budget_inr: float = 3000
    max_steps: int = 4
    required: list[str] = field(default_factory=lambda: ["Cleansers", "Moisturizers", "Sunscreen"])
    exclude_groups: list[str] = field(default_factory=list)
    owned: list[str] = field(default_factory=list)
    sensitive: bool = False
    max_per_category: int = 1
    candidates_per_category: int = 15
    personal_shift: dict | None = None        # product_id -> utility shift from feedback learning
    allowed: set | None = None                # only these products (e.g. the ones with a real photo)


class RoutineOptimizer:
    def __init__(self, products: pd.DataFrame, product_features: pd.DataFrame, suitability: pd.DataFrame,
                 risk: pd.DataFrame):
        self.products = products
        self.groups = {pid: {c[4:] for c in product_features.columns if c.startswith("fg__") and row[c] > 0}
                       for pid, row in product_features.iterrows()}
        self.suit = suitability.set_index(["product_id", "skin_type"])
        self.risk = risk.set_index(["product_id", "skin_type"])["risk_level"].astype(str)
        rules = load_rules()
        self.rules = [(r.group_a, r.group_b, r.severity) for r in rules.itertuples()]
        self.popularity = suitability.drop_duplicates("product_id").set_index("product_id").get("n_reviews")

    # ------------------------------------------------------------------ candidates
    def candidates(self, q: RoutineRequest) -> pd.DataFrame:
        s = self.suit.xs(q.skin_type, level="skin_type")
        df = self.products[["price_inr", "secondary_category"]].join(s, how="inner")
        if q.allowed:
            df = df[df.index.isin(q.allowed) | df.index.isin(q.owned)]
        df["risk_level"] = [self.risk.get((p, q.skin_type), "unknown") for p in df.index]
        df["groups"] = [self.groups.get(p, set()) for p in df.index]
        excl = set(q.exclude_groups)
        owned = set(q.owned)
        keep = df.index.isin(owned) | (
            ~df["groups"].apply(lambda g: bool(g & excl)) & (df["risk_level"] != "high")
            & (df["price_inr"] <= q.budget_inr) & (~df.get("abstain", False)))
        df = df[keep].copy()
        conf = df["confidence_score"] if "confidence_score" in df else 1.0
        df["utility"] = (df["p_suitable"] - 0.5 - df["risk_level"].map({"medium": 0.08, "high": 0.2}).fillna(0)
                         - 0.05 * (1 - conf))
        if q.personal_shift:
            df["utility"] += df.index.map(lambda p: q.personal_shift.get(p, 0.0))
        df["cost"] = np.where(df.index.isin(owned), 0.0, df["price_inr"])
        top = (df[~df.index.isin(owned)].sort_values("utility", ascending=False)
               .groupby("secondary_category").head(q.candidates_per_category))
        return pd.concat([df[df.index.isin(owned)], top])

    def conflict_pairs(self, cand: pd.DataFrame, sensitive: bool) -> list[tuple[int, int]]:
        bad = {"high", "medium"} if sensitive else {"high"}
        rules = [(a, b) for a, b, sev in self.rules if sev in bad]
        g = cand["groups"].tolist()
        pairs = []
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if any((a in g[i] and b in g[j]) or (b in g[i] and a in g[j]) for a, b in rules):
                    pairs.append((i, j))
        return pairs

    # ------------------------------------------------------------------ solvers
    def solve_milp(self, q: RoutineRequest, coverage_bonus: float = 1.0) -> dict:
        """Exact 0-1 program. Required categories are *soft* with a large bonus, so the solver always
        returns the best routine and reports which requirement the budget could not cover."""
        cand = self.candidates(q)
        n = len(cand)
        if n == 0:
            return self._result(cand, np.zeros(0, bool), q, "milp", "no candidates")
        cats = cand["secondary_category"].values
        req = [c for c in q.required if c in cats]
        nz = len(req)
        A, lb, ub = [], [], []

        def add(row_x, lo, hi, row_z=None):
            A.append(np.concatenate([row_x, row_z if row_z is not None else np.zeros(nz)])); lb.append(lo); ub.append(hi)

        add(cand["cost"].values, 0, q.budget_inr)
        add(np.ones(n), 0, q.max_steps)
        for c in np.unique(cats):
            add((cats == c).astype(float), 0, q.max_per_category)
        for k, c in enumerate(req):                 # z_c <= sum_{i in c} x_i
            z = np.zeros(nz); z[k] = 1
            add(-(cats == c).astype(float), -np.inf, 0, z)
        exf = cand["groups"].apply(lambda g: bool(g & EXFOLIANTS)).values.astype(float)
        add(exf, 0, 1 if q.sensitive else 2)
        for i, j in self.conflict_pairs(cand, q.sensitive):
            row = np.zeros(n); row[i] = row[j] = 1
            add(row, 0, 1)
        lo = np.concatenate([cand.index.isin(q.owned).astype(float), np.zeros(nz)])
        cost = -np.concatenate([cand["utility"].values, np.full(nz, coverage_bonus)])
        res = milp(c=cost, integrality=np.ones(n + nz), bounds=Bounds(lo, np.ones(n + nz)),
                   constraints=LinearConstraint(np.array(A), lb, ub), options={"time_limit": 10})
        if res.x is None:
            return self._result(cand, np.zeros(n, bool), q, "milp", "infeasible (owned products break a constraint)")
        return self._result(cand, res.x[:n] > 0.5, q, "milp", "optimal" if res.status == 0 else res.message)

    def solve_greedy(self, q: RoutineRequest, key: str = "utility", name: str = "greedy") -> dict:
        cand = self.candidates(q)
        n = len(cand)
        chosen = np.zeros(n, bool)
        conflicts = {}
        for i, j in self.conflict_pairs(cand, q.sensitive):
            conflicts.setdefault(i, set()).add(j); conflicts.setdefault(j, set()).add(i)
        exf = cand["groups"].apply(lambda g: bool(g & EXFOLIANTS)).values
        cats = cand["secondary_category"].values
        order_all = np.argsort(-cand[key].values, kind="stable")

        def ok(i):
            if chosen[i] or chosen.sum() >= q.max_steps:
                return False
            if (chosen & (cats == cats[i])).sum() >= q.max_per_category:
                return False
            if cand["cost"].values[chosen].sum() + cand["cost"].values[i] > q.budget_inr:
                return False
            if exf[i] and (chosen & exf).sum() >= (1 if q.sensitive else 2):
                return False
            return not any(chosen[j] for j in conflicts.get(i, ()))

        for i in np.where(cand.index.isin(q.owned))[0]:
            chosen[i] = True
        for c in q.required:                       # cover required categories first
            if (chosen & (cats == c)).any():
                continue
            for i in order_all:
                if cats[i] == c and ok(i):
                    chosen[i] = True
                    break
        for i in order_all:                        # then fill remaining steps if useful
            if key == "utility" and cand[key].values[i] <= 0:
                break
            if ok(i):
                chosen[i] = True
        return self._result(cand, chosen, q, name, "heuristic")

    def solve_popularity(self, q: RoutineRequest) -> dict:
        cand = self.candidates(q)
        cand = cand.assign(pop=cand.get("n_reviews", 0))
        self_cand = cand
        tmp = RoutineOptimizer.__new__(RoutineOptimizer)
        tmp.__dict__.update(self.__dict__)
        tmp.candidates = lambda _q: self_cand
        return tmp.solve_greedy(q, key="pop", name="popularity")

    # ------------------------------------------------------------------ output
    def _result(self, cand, chosen, q, method, status) -> dict:
        sel = cand[chosen].copy()
        sel["order"] = sel["secondary_category"].map({c: i for i, c in enumerate(ROUTINE_ORDER)}).fillna(99)
        sel = sel.sort_values("order")
        steps = []
        for pid, r in sel.iterrows():
            g = r["groups"]
            when = "PM" if g & PM_ONLY else ("AM" if g & AM_PREFERRED or r["secondary_category"] == "Sunscreen"
                                              else ("weekly" if r["secondary_category"] == "Masks" else "AM & PM"))
            steps.append({"product_id": pid, "category": r["secondary_category"], "when": when,
                          "price_inr": int(round(r["price_inr"])), "owned": pid in q.owned,
                          "p_suitable": round(float(r["p_suitable"]), 3), "risk_level": r["risk_level"],
                          "utility": round(float(r["utility"]), 3)})
        cats = set(sel["secondary_category"])
        cost = float(sel["cost"].sum())
        exf = int(sel["groups"].apply(lambda g: bool(g & EXFOLIANTS)).sum())
        conflict = bool(self.conflict_pairs(sel, q.sensitive))
        checks = {"budget": cost <= q.budget_inr + 1e-6, "steps": len(sel) <= q.max_steps,
                  "no_redundant_category": bool((sel["secondary_category"].value_counts() <= q.max_per_category).all())
                  if len(sel) else True,
                  "exclusions": not any(g & set(q.exclude_groups) for g in sel["groups"]
                                        if g is not None) or bool(set(sel.index) & set(q.owned)),
                  "no_conflicts": not conflict, "exfoliant_limit": exf <= (1 if q.sensitive else 2)}
        return {"method": method, "status": status, "steps": steps, "total_cost_inr": int(round(cost)),
                "total_utility": round(float(sel["utility"].sum()), 4),
                "mean_p_suitable": round(float(sel["p_suitable"].mean()), 3) if len(sel) else None,
                "required_coverage": round(sum(c in cats for c in q.required) / max(len(q.required), 1), 3),
                "missing_required": [c for c in q.required if c not in cats],
                "constraints": checks, "feasible": all(checks.values()),
                "meets_requirements": all(c in cats for c in q.required)}


def evaluate(opt: RoutineOptimizer, n_scenarios: int = 120, seed: int = C.SEED) -> pd.DataFrame:
    """Random user scenarios -> compare MILP, greedy and popularity routines."""
    rng = np.random.default_rng(seed)
    cats = [c for c in ["Cleansers", "Moisturizers", "Sunscreen", "Treatments", "Toners"]
            if c in set(opt.products["secondary_category"])]
    avoid = ["fragrance", "essential_oil", "drying_alcohol", "comedogenic_oil"]
    rows = []
    for k in range(n_scenarios):
        q = RoutineRequest(skin_type=str(rng.choice(C.SKIN_TYPES)),
                           budget_inr=float(rng.choice([2500, 4000, 6000, 9000, 12000])),
                           max_steps=int(rng.integers(3, 6)),
                           required=list(rng.choice(cats, int(rng.integers(1, 4)), replace=False)),
                           exclude_groups=list(rng.choice(avoid, int(rng.integers(0, 3)), replace=False)),
                           sensitive=bool(rng.random() < .3))
        for solver in (opt.solve_milp, opt.solve_greedy, opt.solve_popularity):
            r = solver(q)
            rows.append({"scenario": k, "method": r["method"], "feasible": r["feasible"],
                         "meets_requirements": r["meets_requirements"],
                         "utility": r["total_utility"], "cost": r["total_cost_inr"],
                         "required_coverage": r["required_coverage"], "steps": len(r["steps"]),
                         "mean_p_suitable": r["mean_p_suitable"]})
    df = pd.DataFrame(rows)
    summ = df.groupby("method").agg(constraint_satisfaction=("feasible", "mean"),
                                    requirements_met=("meets_requirements", "mean"), mean_utility=("utility", "mean"),
                                    mean_cost_inr=("cost", "mean"), category_coverage=("required_coverage", "mean"),
                                    mean_steps=("steps", "mean"), mean_p_suitable=("mean_p_suitable", "mean"))
    best = df.pivot(index="scenario", columns="method", values="utility")
    if "milp" in best:
        summ["share_of_optimal_utility"] = [float((best[m] / best["milp"].where(best["milp"] > 0)).mean())
                                            for m in summ.index]
    return summ.round(3).reset_index()
