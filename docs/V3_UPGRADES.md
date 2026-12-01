# SkinSense v3: what was adopted from the upgrade proposal

## Implemented (core)
| Proposal | Status | Where |
|---|---|---|
| **A. Review Intelligence NLP** | ✅ 7 aspects, rules + TF-IDF/LR model, sentence polarity with negation, personal vs hypothetical/second-hand reactions, per-aspect P/R/F1, product aspect profiles + quotes, annotation sample for real data | `review_intel.py`, `cosmetovigilance.py` |
| **B. Routine Optimizer** | ✅ Exact 0-1 integer program (budget, max steps, required categories, avoidances, owned products, conflict pairs, exfoliant cap, no redundant categories) vs greedy and popularity; constraint satisfaction, cost, coverage, % of optimal utility | `optimizer.py` |
| **C. Personalized Feedback Learning** | ✅ Bayesian linear preference updating over function groups; 4 feedback options; inspect / undo / reset; offline simulated study (NDCG@10 vs feedback count); feeds the For-you list and the optimiser | `feedback.py` |
| **D. Evidence Confidence Engine** | ✅ Data (reviews), model (bootstrap ensemble), input (ingredient mapping), distribution (OOD) and decision-margin uncertainty → High/Medium/Low + reasons; risk-coverage curve, accuracy by level | `confidence.py` |
| **E. Ingredient Knowledge Graph** | ✅ NetworkX graph with CONTAINS, HAS_FUNCTION, BELONGS_TO_CATEGORY, ASSOCIATED_WITH_REACTION_REPORTS, PREFERENCE_ASSOCIATION, SIMILAR_TO; similarity explanations, ingredient look-up, function search, coverage stats | `knowledge_graph.py` |

## Implemented (cheap optional extensions)
| Proposal | Status |
|---|---|
| F. Formulation change detection | ✅ Compare any two ingredient lists (added/removed, Jaccard, concentration-weighted similarity, position changes, function diff), shown in the Compare tab |
| G. Price & value intelligence | ✅ Size parsing → cost per 10 mL, category price percentiles, value label |
| H. Routine overload screening | ✅ Active/exfoliant counts, repeated actives, routine length, optional discomfort note; wording is "screening aid" |

## Deferred (future work)
| Proposal | Reason |
|---|---|
| I. Temporal feedback tracking | Needs persistent user storage and longitudinal consent; temporal association is not causal |
| J. Multimodal (review-embedding) model | Review text isn't available for unseen products; plan: compare structured vs structured+embeddings on seen products |
| Conformal prediction, contextual bandits | Advanced extensions on top of the confidence engine and feedback learner |

## Demoted / cut
| Feature | Treatment |
|---|---|
| K-Means product clustering | Cut (no clear purpose next to the knowledge graph) |
| ViT skin classification, ITA | "Experimental" tab; self-reported skin type is the primary input |
| Acne severity | Deferred |
| Climate tips | Kept only as a small chat extra |
| Counterfactual explanations | Kept, labelled "model-estimated associations, not causal effects" |
| Hard-coded conflicts | Now feed the optimiser (hard constraints) and screening |

## Language changes
"Suitability" → **"preference match"** in the UI; reaction outputs → "reaction reports / statistical signals"; feedback → "subjective experience"; optimiser → "preference optimisation, not medical advice".
