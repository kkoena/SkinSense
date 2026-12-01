# Model Card: SkinSense

Fill in the numbers from `reports/` after running the pipeline on the real data.

## 1. Suitability model (M2)
| Item | Details |
|---|---|
| Task | Predict P(user would recommend product) for a product × skin type pair |
| Model | LightGBM (class-weighted) + isotonic calibration |
| Training data | Sephora skincare reviews with skin type (Kaggle), ~200k sampled; incentivized reviews removed |
| Features | Skin type, position-weighted INCI ingredients (top 300), ~35 ingredient function groups, log price (₹), brand / category codes |
| Excluded (leakage) | rating, loves count, helpfulness/feedback counts, value price |
| Evaluation | Held-out **unseen products** (GroupShuffleSplit by product) |
| Results | AUROC: ___ · PR-AUC (not suitable): ___ · ECE: ___ (before calibration ___) |
| Baselines | Majority ___ · Category avg ___ · Brand avg ___ · Category×skin avg ___ · Logistic regression ___ |
| Abstention | Coverage ___ %; abstains near the decision boundary or for unusual ingredient profiles; accuracy answered ___ vs abstained ___ |
| Fairness (skin tone) | AUROC gap ___ (worst: ___, best: ___) |
| Intended use | Consumer guidance and education; not medical advice |
| Limitations | Self-reported reviews, US Sephora customers, associations not causation |

## 2. Skin-type image model (M6)
| Item | Details |
|---|---|
| Task | Classify face photo as dry / normal / oily |
| Model | ViT-Small (patch16, 224), ImageNet-pretrained, fine-tuned |
| Data | Kaggle "Oily, Dry and Normal Skin Types" |
| Results | Val accuracy ___ · test accuracy ___ · macro-F1 ___ |
| Fairness | Accuracy by ITA skin-tone group: see `reports/vit_fairness_ita.csv` |
| Safeguards | Photo quality gate, user confirmation, images never stored |
| Limitations | Lighting/makeup sensitivity; noisy labels; under-representation of darker skin tones |

## 3. Cosmetovigilance (M4)
| Item | Details |
|---|---|
| Reaction detector | Lexicon + negation + treatment cues + purging separation |
| Validation | Precision ___ / recall ___ on ___ hand-labelled reviews |
| Signal method | ROR, PRR, Mantel-Haenszel OR stratified by category, BH-FDR 5%, ≥ 20 reports |
| Caveat | Signals are statistical associations, not proof of causation |

## 4. Chat advisor (M7)
| Item | Details |
|---|---|
| Design | LLM + function calling over SkinSense tools + review RAG |
| Groundedness | ___ % of answers have every number traceable to a tool result |
| Guardrails | ___ % of medical / off-topic queries correctly redirected |

## 5. Evidence Confidence Engine (v3)
| Item | Details |
|---|---|
| Signals | Review count (data), 5-model product-bootstrap spread (model), ingredient-mapping completeness (input), nearest-neighbour distance (distribution), decision margin |
| Output | High / Medium / Low with reasons; abstains on Low, out-of-distribution or < 40% mapped ingredients |
| Results | Accuracy at 100% → 50% coverage: ___ → ___ · accuracy by level High ___ / Medium ___ / Low ___ |

## 6. Review Intelligence NLP (v3)
| Item | Details |
|---|---|
| Aspects | effectiveness, texture, application, value, duration, context, reaction |
| Methods | Rule lexicons + polarity with negation; TF-IDF + logistic regression (multi-label) |
| Evaluation | Macro-F1 rules ___ / ML ___ on ___ annotated reviews; per-aspect P/R in `reports/review_nlp_eval.json` |
| Limitation | Simulated text is templated (upper bound); real benchmark needs manual annotation |

## 7. Routine Optimizer (v3)
| Item | Details |
|---|---|
| Method | 0-1 integer program (scipy MILP / HiGHS) |
| Evaluation | Requirements met MILP ___ vs greedy ___ vs popularity ___; hard-constraint satisfaction ___ |
| Boundary | Preference optimisation, not medical advice |

## 8. Personalized Feedback Learning (v3)
| Item | Details |
|---|---|
| Method | Bayesian linear regression over ingredient function groups (prior τ = 0.8, noise σ = 0.6) |
| Evaluation | Offline simulated users: NDCG@10 ___ (0 items) → ___ (20 items) |
| Boundary | Learns subjective preferences; never infers allergies or medical sensitivities |
