"""End-to-end SkinSense training pipeline (M1-M5b, M8).

Usage:
    python run.py train --data-dir data/raw [--sample 200000]
    (or python scripts/train.py ...)

Outputs:
    models/skinsense_bundle.joblib      everything the app/chat needs
    reports/*.json|csv|png              results for the report
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C
from . import cosmetovigilance as CV
from . import explain as EX
from .data_prep import data_card, load_raw, prepare
from .fairness import by_group
from .metrics import reliability_curve
from . import knowledge_graph as KGM
from . import review_intel as RI
from .confidence import ConfidenceEngine
from .feedback import simulate_feedback_study
from .formulation import value_table
from .optimizer import RoutineOptimizer
from .optimizer import evaluate as evaluate_optimizer
from .recommender import DupeRecommender, evaluate_loo
from .simulate import validate_against_truth
from .suitability import build_matrix, train


TIMINGS: dict[str, float] = {}
_CUR = {"name": None, "t": time.time()}


def stage(name: str):
    """Close the running stage (record its duration) and start a new one."""
    now = time.time()
    if _CUR["name"]:
        TIMINGS[_CUR["name"]] = round(now - _CUR["t"], 2)
    _CUR.update(name=name, t=now)


def log(msg, stage_name: str | None = None):
    if stage_name:
        stage(stage_name)
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(C.DATA_RAW))
    ap.add_argument("--sample", type=int, default=C.REVIEW_SAMPLE)
    ap.add_argument("--keep-incentivized", action="store_true")
    ap.add_argument("--reports", default=str(C.REPORTS))
    ap.add_argument("--models", default=str(C.MODELS))
    ap.add_argument("--bundle-name", default="skinsense_bundle.joblib")
    ap.add_argument("--demo", action="store_true", help="mark bundle as simulated demo data")
    a = ap.parse_args(argv)
    R, M = Path(a.reports), Path(a.models)
    R.mkdir(parents=True, exist_ok=True); M.mkdir(parents=True, exist_ok=True)

    # ---------------- M1
    log("M1 loading + preparing data", "M1_data_prep_s")
    raw_p, raw_r = load_raw(a.data_dir)
    d = prepare(raw_p, raw_r, sample=a.sample, drop_incentivized=not a.keep_incentivized)
    d.products = d.products.join(value_table(d.products))          # price / value intelligence
    card = data_card(d, raw_p, raw_r)
    jdump(card, R / "data_card.json")
    log(f"   {card['skincare_products_with_ingredients']} products, {card['modelling_reviews']} reviews, "
        f"recommend rate {card['recommend_rate']:.1%}")

    # ---------------- M2
    log("M2 preference model (product-grouped split, calibration) + evidence confidence engine", "M2_suitability_s")
    sm, res, splits = train(d)
    jdump(res, R / "suitability_results.json")
    cal = res["skinsense_calibrated"]
    log(f"   test AUROC {cal['auroc']:.3f} | ECE {cal['ece']:.3f} | "
        f"logreg {res['baseline_logistic_regression']['auroc']:.3f} | "
        f"category avg {res['baseline_category_avg']['auroc']:.3f}")

    X = build_matrix(d)
    te = splits["test"]
    y_te = d.reviews.loc[te, "is_recommended"].values
    p_raw, p_cal = sm.raw(X.loc[te]), sm.proba(X.loc[te])
    conf_engine = ConfidenceEngine().fit(d, sm, splits)
    suit_table = conf_engine.table(sm, d.product_features)
    conf_eval = conf_engine.evaluate(sm, d, te)
    if "source" in d.reviews:                                   # Sephora vs Nykaa (Indian buyers)
        from sklearn.metrics import roc_auc_score
        src = d.reviews.loc[te, "source"].fillna("sephora").values
        by_src = {}
        for s_ in sorted(set(src)):
            m = src == s_
            by_src[s_] = {"test_reviews": int(m.sum()), "liked_rate": round(float(y_te[m].mean()), 3),
                          "auroc": round(float(roc_auc_score(y_te[m], p_cal[m])), 3)
                          if len(set(y_te[m])) > 1 else None}
        res["by_source"] = by_src
        jdump(res, R / "suitability_results.json")
        log("   by source: " + ", ".join(f"{k} AUROC {v['auroc']} on {v['test_reviews']:,} reviews"
                                         for k, v in by_src.items()))
    jdump(conf_eval, R / "confidence_engine.json")
    rc = pd.DataFrame(conf_eval["risk_coverage"])
    log(f"   confidence engine: accuracy {rc['accuracy'].iloc[0]:.3f} at 100% coverage -> "
        f"{rc['accuracy'].iloc[-1]:.3f} at 50% | abstain {conf_eval['abstain_rate']:.1%}")
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, p in [("uncalibrated", p_raw), ("calibrated (isotonic)", p_cal)]:
        xs, ys, _ = reliability_curve(y_te, p)
        ax.plot(xs, ys, marker="o", label=name)
    ax.plot([0, 1], [0, 1], "k:", label="perfect")
    ax.set(xlabel="Predicted preference match", ylabel="Observed recommend rate",
           title="Reliability diagram (unseen products)")
    ax.legend(); fig.tight_layout(); fig.savefig(R / "reliability_diagram.png", dpi=160); plt.close(fig)

    # ---------------- M3
    log("M3 explainability: ablation, group effects by skin type, SHAP", "M3_explain_s")
    abl = EX.ablation(d, splits)
    abl.to_csv(R / "ablation.csv", index=False)
    eff = EX.group_effects_by_skin(sm, d, X.loc[te], d.reviews.loc[te, "skin_type"])
    eff.to_csv(R / "group_effects_by_skin_pp.csv")
    shp = EX.shap_summary(sm, X.loc[te])
    if shp is not None:
        shp.head(40).to_csv(R / "shap_top_features.csv", index=False)
    if not eff.empty:
        top = eff.abs().max(axis=1).sort_values(ascending=False).head(15).index
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(eff.loc[top].values, cmap="RdBu", vmin=-np.nanmax(np.abs(eff.loc[top].values)),
                       vmax=np.nanmax(np.abs(eff.loc[top].values)), aspect="auto")
        ax.set_xticks(range(eff.shape[1]), eff.columns); ax.set_yticks(range(len(top)), top)
        fig.colorbar(im, label="model-estimated association (pp)")
        ax.set_title("Ingredient-group effects by skin type"); fig.tight_layout()
        fig.savefig(R / "group_effects_by_skin.png", dpi=160); plt.close(fig)

    # ---------------- M4
    log("M4 cosmetovigilance: reaction flags, ROR/PRR, Mantel-Haenszel, BH", "M4_cosmetovigilance_s")
    flags = CV.flag_reviews(d.reviews)
    jdump({k: int(v) for k, v in flags.sum().items()} | {"n_reviews": int(len(flags))},
          R / "reaction_flag_counts.json")
    CV.validation_sample(d.reviews, flags).to_csv(R / "reaction_validation_sample.csv", index=False)
    sig = CV.signal_table(d.reviews, flags, d.product_features, d.products, d.group_cols)
    sig.to_csv(R / "cosmetovigilance_signals.csv", index=False)
    risk = CV.product_risk(d.reviews, flags, d.products)
    risk.to_csv(R / "product_reaction_risk.csv", index=False)
    log(f"   {int(flags['rx_adverse'].sum())} adverse-reaction reviews | "
        f"{int(sig['signal'].sum()) if len(sig) else 0} signals")

    # ---------------- Review Intelligence NLP
    log("Review intelligence: aspects, sentiment, personal vs hypothetical reactions", "Review_NLP_s")
    extracted = RI.extract(d.reviews, flags=flags)
    review_profiles = RI.product_profiles(d.reviews, extracted)
    quotes = RI.quotes_table(d.reviews, extracted)
    gold_path = Path(a.data_dir) / "review_gold.csv"
    review_eval = None
    if gold_path.exists():
        review_eval, _ = RI.evaluate(d.reviews, pd.read_csv(gold_path), extracted)
        jdump(review_eval, R / "review_nlp_eval.json")
        log(f"   aspect macro-F1 rules {review_eval['rules']['macro_f1']:.3f} | "
            f"TF-IDF+LR {review_eval['ml_tfidf_logreg']['macro_f1']:.3f} | reaction P/R "
            f"{review_eval['reaction_detector']['precision']:.2f}/{review_eval['reaction_detector']['recall']:.2f}")
    ann = d.reviews.sample(min(200, len(d.reviews)), random_state=C.SEED)[["product_id", "text"]]
    for asp in RI.ASPECTS:
        ann[f"human_{asp}"] = ""
    ann.to_csv(R / "review_annotation_sample.csv", index=False)

    # ---------------- M5
    log("M5 recommender: leave-one-out evaluation", "M5_recommender_s")
    content_cols = d.group_cols + d.ingredient_cols
    loo, best_w = evaluate_loo(d.product_features, d.products, content_cols, d.interactions)
    loo.to_csv(R / "recommender_eval.csv", index=False)
    # dupes must stay ingredient-similar: keep at least half the weight on content
    wc = max(best_w[0], 0.5)
    rest = best_w[1] + best_w[2]
    w = (wc, (1 - wc) * (best_w[1] / rest if rest else 0.5), (1 - wc) * (best_w[2] / rest if rest else 0.5))
    rec = DupeRecommender(d.product_features, d.products, content_cols, weights=w).fit_colike(d.interactions)

    # ---------------- decision support: routine optimizer, feedback learning, knowledge graph
    log("Routine optimizer (MILP vs greedy vs popularity), feedback learning study, knowledge graph",
        "Decision_support_s")
    opt = RoutineOptimizer(d.products, d.product_features, suit_table, risk)
    opt_eval = evaluate_optimizer(opt, n_scenarios=80)
    opt_eval.to_csv(R / "routine_optimizer_eval.csv", index=False)
    fb_eval = simulate_feedback_study(suit_table, d.product_features, n_users=200)
    fb_eval.to_csv(R / "feedback_learning_eval.csv", index=False)
    kg_graph = KGM.build(d.products, d.ingredient_to_groups, sig, eff, rec)
    kg = KGM.KnowledgeGraph(kg_graph)
    kg_stats = kg.stats() | {"similar_same_category_rate": kg.similar_same_category_rate()}
    jdump(kg_stats, R / "knowledge_graph.json")
    log(f"   optimizer requirements met: " + ", ".join(
        f"{r.method} {r.requirements_met:.0%}" for r in opt_eval.itertuples())
        + f" | feedback NDCG@10 {fb_eval['ndcg@10'].iloc[0]:.3f} -> {fb_eval['ndcg@10'].iloc[-1]:.3f}"
        + f" | KG {sum(kg_stats['nodes'].values())} nodes")

    # ---------------- M8
    log("M8 fairness by skin tone", "M8_fairness_s")
    if "skin_tone" in d.reviews:
        ft, gap = by_group(y_te, p_cal, d.reviews.loc[te, "skin_tone"].values)
        ft.to_csv(R / "fairness_skin_tone.csv", index=False)
        jdump(gap, R / "fairness_gap.json")

    gap = locals().get("gap", {})
    # ---------------- simulation validation (only when ground truth exists)
    truth_path = Path(a.data_dir) / "simulation_truth.json"
    sim_val = None
    if truth_path.exists():
        sim_val = validate_against_truth(sig, eff, json.loads(truth_path.read_text()))
        jdump(sim_val, R / "simulation_validation.json")
        log(f"   simulation check: {sim_val}")

    # ---------------- bundle
    log("Saving bundle", "bundle_s")
    adverse = d.reviews[flags["rx_adverse"] == 1][["product_id", "skin_type", "text"]]
    snippets = adverse.assign(text=adverse["text"].str.slice(0, 240))
    # review texts for the chat (RAG) and for "what reviewers say" under each product: up to 40 per product,
    # so every reviewed product (Sephora and Nykaa) keeps some, with ratings for praise vs criticism
    keep = [c for c in ["product_id", "skin_type", "text", "rating", "is_recommended", "source"] if c in d.reviews]
    corpus = d.reviews[keep]
    corpus = corpus[corpus["text"].str.len() > 40]
    corpus = (corpus.sample(frac=1.0, random_state=C.SEED).groupby("product_id", sort=False).head(40)
              .reset_index(drop=True))
    keep_cols = [c for c in ["product_name", "brand_name", "price_inr", "secondary_category",
                             "tertiary_category", "inci", "size", "size_ml", "price_per_10ml_inr",
                             "category_price_pct", "category_per_ml_pct", "country", "source",
                             "source_url", "ingredients_note"] if c in d.products]
    bundle = {
        "products": d.products[keep_cols],
        "product_features": d.product_features,
        "model": sm,
        "risk": risk, "signals": sig, "snippets": snippets, "corpus": corpus,
        "recommender": rec, "kg": kg_graph, "review_profiles": review_profiles, "quotes": quotes,
        "_explain_data": SimpleNamespace(group_cols=d.group_cols, ingredient_cols=d.ingredient_cols,
                                         ingredient_to_groups=d.ingredient_to_groups),
        "suitability": suit_table, "is_demo": bool(a.demo),
        "results": {"suitability": res, "ablation": abl.to_dict("records"),
                    "recommender": loo.to_dict("records"), "data_card": card,
                    "group_effects": eff, "fairness": locals().get("ft"), "fairness_gap": gap,
                    "simulation_validation": sim_val, "confidence": conf_eval, "review_nlp": review_eval,
                    "routine_optimizer": opt_eval.to_dict("records"), "feedback_learning": fb_eval.to_dict("records"),
                    "knowledge_graph": kg_stats},
    }
    joblib.dump(bundle, M / a.bundle_name, compress=3)
    stage("end")
    TIMINGS.pop("end", None)
    TIMINGS["total_s"] = round(sum(TIMINGS.values()), 2)
    jdump(TIMINGS, R / "timings.json")
    log(f"Done in {TIMINGS['total_s']}s. See {R} and {M / a.bundle_name}")
    return bundle


if __name__ == "__main__":
    main()
