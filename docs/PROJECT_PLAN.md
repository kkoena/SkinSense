# SkinSense
### An AI Skincare Advisor for Personalized Suitability Prediction, Skin Analysis and Cosmetovigilance

> 4th Year Capstone Project · Machine Learning · Plan & Documentation (v2: all refinements included)

---

## 1. Documentation Fields

### Project Name
**SkinSense: An AI Skincare Advisor for Personalized Suitability Prediction, Skin Analysis and Cosmetovigilance**

### Goals
The goal of this project is to build an explainable, trustworthy AI system that helps users decide which skincare products suit their skin, flags products and ingredients likely to cause adverse reactions, and explains its advice through a conversational assistant. Users can upload a photo of their skin, and a fine-tuned vision transformer (ViT) will estimate skin type, with a photo-quality check, automatic skin-tone estimation and Grad-CAM heatmaps. A calibrated LightGBM model trained on the Sephora dataset (~8.5k products, ~1M reviews) will predict product suitability for each skin type, including brand-new products with no reviews. It will use ingredient function groups and ingredient-order weighting, target an AUROC of at least 0.70 against baselines, and say "not enough evidence" when uncertain. SHAP, ablation and counterfactual explanations will show which ingredients help or hurt each skin type. Reaction signals will be detected from reviews using pharmacovigilance methods (Reporting Odds Ratio and Proportional Reporting Ratio), with adjustment for confounding and multiple testing. The system will recommend cheaper alternatives (evaluated with Hit@10 and NDCG@10), check routines for ingredient conflicts, and audit fairness across skin tones. An LLM-based chat assistant using retrieval-augmented generation (RAG) and function calling will answer questions grounded in model outputs and real reviews, with safety guardrails. The system will be deployed as a Streamlit app with ₹ pricing and climate-aware tips, and validated through a user study.

### Novelty
Most skincare recommenders rely on popularity or text similarity, most skin-analysis apps stop at classification or push sponsored products, and most AI beauty chatbots answer from general LLM knowledge, which can be wrong. SkinSense is new in seven ways:

1. **Personalized, cold-start prediction:** predicts suitability for each product × skin type pair, and works on brand-new products from their ingredient list alone.
2. **Real cosmetovigilance:** applies drug-safety methods (ROR/PRR disproportionality analysis, confounding-by-indication adjustment, multiple-testing correction) to over a million consumer reviews to find ingredient–reaction signals.
3. **Ingredient-aware modelling:** groups ingredients by function (CosIng) and weights them by their position in the ingredient list as a proxy for concentration.
4. **Image-to-recommendation pipeline:** a vision transformer's skin assessment feeds directly into evidence-based predictions, reaction warnings and affordable alternatives.
5. **Grounded AI advisor:** the chatbot calls trained models, retrieves real review evidence and checks routine conflicts before answering, which reduces hallucination and makes every answer traceable.
6. **Trustworthy outputs:** calibrated probabilities, abstention when evidence is thin, and counterfactual explanations ("without fragrance, suitability rises from 54% to 71%").
7. **Fairness audit:** checks both the product model and the image model across skin tones, using automatic skin-tone estimation (ITA) where labels are missing.

---

## 2. Problem Statement
Skincare shoppers choose products based on popularity, marketing and price, with no personalized evidence of whether a product will suit their skin. Many users don't know their skin type, new products have no reviews to rely on, and products or ingredients that cause breakouts or irritation for certain skin types aren't systematically flagged, even though thousands of consumer reviews report these reactions.

---

## 3. Research Questions
| # | Question |
|---|---|
| RQ1 | Do ingredients predict consumer satisfaction once price and brand are controlled for, including for unseen products? |
| RQ2 | Do ingredient effects differ across skin types? |
| RQ3 | Can pharmacovigilance methods applied to consumer reviews reveal reliable ingredient–reaction signals? |
| RQ4 | Can skin type be estimated from a photo accurately and fairly across skin tones? |
| RQ5 | Do users find grounded, explained recommendations usable and trustworthy? |

---

## 4. System Architecture

```
                ┌──────────────────────────────────────────────────┐
                │                  STREAMLIT APP                   │
                │ Skin Scan · Product Check · Dupes · Routine ·    │
                │ Ask SkinSense · Insights                         │
                └───────┬────────────────────┬─────────────────────┘
                        │                    │
     ┌──────────────────▼──────┐   ┌─────────▼────────────────────────────┐
     │ M6 Skin Image Analysis  │   │ M7 AI Chat Advisor (LLM + RAG)       │
     │ quality gate → crop →   │   │ function calling · profile memory ·  │
     │ ViT → skin type + ITA   │   │ guardrails · climate tips (₹)        │
     │ tone + Grad-CAM         │   └──┬─────────┬─────────┬─────────┬─────┘
     └──────────┬──────────────┘      │         │         │         │
                │ skin type           │         │         │         │
                ▼                     ▼         ▼         ▼         ▼
 ┌───────────────────────────┐ ┌────────────┐ ┌────────┐ ┌────────┐ ┌───────────┐
 │ M2 Suitability Model      │ │ M4 Cosmeto-│ │ M5 Dupe│ │ M5b    │ │ FAISS     │
 │ LightGBM + calibration +  │ │ vigilance  │ │ Recom- │ │Routine │ │ review    │
 │ abstention                │ │ ROR / PRR  │ │ mender │ │Conflict│ │ RAG       │
 │ M3 SHAP · ablation ·      │ │            │ │        │ │Checker │ │           │
 │ counterfactuals           │ │            │ │        │ │        │ │           │
 └────────────┬──────────────┘ └─────┬──────┘ └───┬────┘ └───┬────┘ └─────┬─────┘
              └──────────────────────┴────────┬───┴──────────┴────────────┘
                                              ▼
                   ┌──────────────────────────────────────────────────┐
                   │ M1 Data Prep · Sephora products + reviews ·      │
                   │ INCI parsing · CosIng function groups ·          │
                   │ position weights · bias filters                  │
                   └──────────────────────────────────────────────────┘
              M8 Fairness Audit (M2 + M6)   ·   M10 User Study + Model/Data Cards
```

---

## 5. Datasets & Resources
| Purpose | Source | Notes |
|---|---|---|
| Products & reviews | Kaggle: *Sephora Products and Skincare Reviews* | ~8.5k products, ~1M reviews; ingredients, price, brand, category, `is_recommended`, skin type, skin tone, review text |
| Ingredient functions | EU **CosIng** database | Maps INCI names → functions (humectant, exfoliant, fragrance, preservative…) |
| Comedogenic / irritant lists | Published comedogenicity ratings + known irritant lists | Small curated lookup table |
| Skin type images | Kaggle: *Oily, Dry and Normal Skin Types* | ~3k face images |
| Acne severity (optional) | ACNE04 | ~1.4k graded images |
| Image fairness | Fitzpatrick17k / Google SCIN | Skin-tone labels; ITA computed where missing |
| Routine conflict rules | Curated rule table | e.g. retinoid + AHA/BHA, vitamin C + benzoyl peroxide |

---

## 6. Modules

### M1 — Data Preparation & Feature Engineering
- Filter to skincare products and reviews with a skin type; sample ~200k reviews to fit Colab RAM.
- **Remove leaky features:** rating, value-per-$, helpful votes, loves count.
- **Bias filter:** flag or drop reviews that mention free or gifted products ("received this product free").
- **INCI parsing:** split and normalize ingredient names (lowercase, synonyms, strip percentages).
- **⭐ Function groups:** map ingredients to ~30 CosIng function groups (humectant, emollient, AHA, BHA, retinoid, fragrance, essential oil, alcohol denat., comedogenic oil, preservative, UV filter, etc.).
- **⭐ Position weighting:** weight each ingredient by its rank in the INCI list (e.g. `1/rank`) as a concentration proxy.
- Features: top-300 ingredients (position-weighted) + function-group scores + price (₹ converted) + category + brand + skin type.
- Data card: rows, missing values, class balance, filters applied.

### M2 — Suitability Prediction Model
- **Target:** `is_recommended` (0/1).
- **Model:** LightGBM with class weighting; skin type × function-group interactions.
- **Split:** GroupKFold **by product**, which tests cold-start on unseen products.
- **Baselines:** majority class, product-average, logistic regression.
- **⭐ Calibration:** isotonic regression; reliability diagram and Brier score.
- **Abstention:** return "Not enough evidence" when the probability falls in an uncertain band (e.g. 0.45–0.55) or the product's function profile is far from the training data. Optional: conformal prediction sets.
- **Cold-start claim:** report performance separately for products with few reviews.

### M3 — Explainability, Ablation & Counterfactuals
- SHAP global + per-prediction ("exfoliants ↓ for sensitive skin, humectants ↑ for dry skin").
- SHAP broken down by skin type (answers RQ2).
- **Ablation:** ingredients only vs. price/brand only vs. function groups only vs. all (answers RQ1).
- **Counterfactuals:** remove or replace one function group (e.g. fragrance → none) and report the change in suitability.

### M4 — Cosmetovigilance (Reaction Detection)
- **Reaction flagging:** a keyword lexicon (*breakout, broke me out, rash, burning, stinging, itchy, irritation, redness, allergic*), upgraded to zero-shot NLI classification if time permits.
- **Negation handling:** "no breakouts", "didn't irritate" ≠ reaction (negation window / NegEx-style rules).
- **Purging vs. breakout:** separate expected purging (retinoids/acids) from adverse breakouts.
- **Validation:** 100–150 hand-labelled reviews → precision / recall.
- **⭐ Disproportionality analysis:** for each ingredient / function group × reaction × skin type, compute:
  - **ROR** (Reporting Odds Ratio) with 95% CI,
  - **PRR** (Proportional Reporting Ratio).
  - Signal = ROR lower CI > 1 and ≥ 20 reports (minimum support).
- **⭐ Confounding by indication:** compare within the same category (e.g. acne treatments vs. other acne treatments) and stratify by skin type, so acne products aren't blamed for acne-prone users' breakouts.
- **Multiple testing:** Benjamini–Hochberg FDR correction across all ingredient tests.
- Output per product: reaction risk + signalled ingredients + example review snippets.

### M5 — Dupe Recommender
- Hybrid score = function-group / ingredient cosine similarity + co-liked signal (users who recommended A also recommended B).
- Filters: same category, lower price (₹), suitability above a threshold, no signalled reaction ingredients for the user's skin type.
- K-Means product clusters, validated with silhouette score and named by their top function groups.
- Output: top 3 dupes + similarity + "you save ₹X".

### M5b — Routine Conflict Checker
- Rule table of conflicting combinations: retinoid + AHA/BHA, retinoid + benzoyl peroxide, vitamin C + benzoyl peroxide, several exfoliants together, too many actives for sensitive skin.
- Input: the user's routine (list of products) → output: conflicts, the reason, and a suggestion (e.g. alternate AM/PM).

### M6 — Skin Image Analysis
- **⭐ Quality gate:** MediaPipe face detection and crop; reject blurry (Laplacian variance), dark or over-exposed images → "Please retake in natural light".
- **Model:** fine-tune pretrained **ViT** (`vit_small`) or ConvNeXt/Swin via `timm`; augmentation (brightness, color jitter, flips).
- **Outputs:** skin type (oily / dry / normal) + confidence; optionally acne severity.
- **Explainability:** Grad-CAM / attention maps.
- **⭐ ITA skin-tone estimation:** compute the Individual Typology Angle from skin pixels (CIELAB) to group images by tone for the fairness audit.
- **Agreement check:** compare photo-predicted with self-reported skin type and report the match rate.
- **User confirmation** before passing results on; images processed in memory only.

### M7 — AI Chat Advisor (LLM + RAG)
- **LLM:** Gemini or Groq free API (or a small open model).
- **Function calling:** `analyze_skin()`, `predict_suitability()`, `get_reaction_risk()`, `find_dupes()`, `check_routine()`, `explain_prediction()`.
- **RAG:** ~50k review snippets embedded with `all-MiniLM-L6-v2` in FAISS; answers cite reviews.
- **Profile memory:** skin type, concerns, budget (₹) and routine, kept for the session.
- **Climate-aware tips:** rule-based (e.g. humid monsoon → lighter gel textures; dry Delhi winter → humectants and barrier repair).
- **Guardrails:** no diagnosis; symptoms → "please consult a dermatologist"; off-topic → polite refusal; answers only from tool outputs and retrieved evidence.

### M8 — Fairness Audit
- M2: AUROC and calibration per skin tone (dataset labels).
- M6: accuracy per ITA skin-tone group.
- Report gaps and mitigations (reweighting, threshold adjustment, more diverse data).

### M9 — Streamlit App
| Tab | Shows |
|---|---|
| Skin Scan | Photo → quality check → skin type + confidence + Grad-CAM |
| Product Check | Suitability % (calibrated) or "Not enough evidence", SHAP reasons, counterfactual, reaction risk + review evidence |
| Find Dupes | Top 3 cheaper alternatives, similarity, ₹ saved |
| My Routine | Conflict warnings + AM/PM suggestions |
| Ask SkinSense | Grounded chat advisor with profile memory |
| Insights | Ingredient effects by skin type, ROR/PRR signal table, fairness results |

### M10 — User Study & Documentation
- **User study:** 8–10 participants complete 3 tasks with the app (check a product, find a dupe, ask the chatbot).
  - **System Usability Scale (SUS)** score.
  - Trust rating (1–5): "Would you rely on this recommendation?"
  - Short qualitative feedback.
- **Model card** (M2, M6) and **data card** (M1): purpose, data, metrics, fairness, limitations.

---

## 7. Evaluation Plan
| Component | Metrics | Baseline / Target |
|---|---|---|
| Suitability model (M2) | AUROC, F1, PR-AUC | Beat majority, product-avg, logistic regression; AUROC ≥ 0.70 |
| Calibration (M2) | Brier score, reliability diagram, ECE | ECE ≤ 0.05 after calibration |
| Abstention (M2) | Accuracy on answered vs. abstained cases; coverage | Higher accuracy on answered set |
| Cold-start (M2) | AUROC on products with < 10 reviews | Report vs. overall |
| Ingredient impact (M3) | Ablation ΔAUROC, SHAP | Ingredients/function groups add value beyond price & brand |
| Reaction flagging (M4) | Precision, recall on hand-labelled set | Precision ≥ 0.80 |
| Reaction signals (M4) | ROR/PRR with 95% CI, BH-adjusted p-values | Signals reported with CI; known irritants (e.g. fragrance, denatured alcohol) as sanity check |
| Dupe recommender (M5) | Hit@10, NDCG@10; silhouette score | Beat popularity and random |
| Routine checker (M5b) | Rule coverage on 20 test routines | 100% known conflicts caught |
| Skin image model (M6) | Accuracy, macro-F1, confusion matrix; quality-gate rejection rate; photo vs. self-report agreement | 60–75% accuracy; beat majority |
| Chat advisor (M7) | Groundedness on 30 questions (LLM-as-judge + manual check); guardrail pass rate | ≥ 90% grounded; 100% medical queries redirected |
| Fairness (M8) | Metric gaps across skin tones (M2 + M6) | Report and discuss |
| User study (M10) | SUS score, trust rating | SUS ≥ 68 (above average) |

---

## 8. Tech Stack
| Layer | Tools |
|---|---|
| Data & ML | Python, Pandas, NumPy, scikit-learn, LightGBM |
| Statistics | statsmodels (CIs, BH correction) |
| Explainability | SHAP, `pytorch-grad-cam` |
| Vision | PyTorch, `timm` / Hugging Face (ViT), MediaPipe, OpenCV, scikit-image (CIELAB for ITA) |
| NLP / RAG | sentence-transformers, FAISS, Hugging Face zero-shot (optional) |
| LLM | Gemini / Groq API (function calling) |
| App | Streamlit |
| Compute | Google Colab (free T4 GPU) |

---

## 9. Project Structure
```
skinsense/
├── data/                       # raw + processed (not committed)
│   └── lookups/                # cosing_functions.csv, comedogenic.csv, conflict_rules.csv
├── notebooks/
│   ├── 01_data_prep.ipynb
│   ├── 02_suitability_model.ipynb      # + calibration, abstention
│   ├── 03_explainability.ipynb         # SHAP, ablation, counterfactuals
│   ├── 04_cosmetovigilance.ipynb       # flags, negation, ROR/PRR, BH
│   ├── 05_recommender_routine.ipynb
│   ├── 06_skin_image_vit.ipynb         # quality gate, ViT, Grad-CAM, ITA
│   ├── 07_chat_eval.ipynb
│   └── 08_fairness.ipynb
├── models/                     # lgbm.pkl, calibrator.pkl, vit_skin.pt, faiss.index
├── app/
│   ├── app.py                  # Streamlit UI
│   ├── tools.py                # analyze_skin, predict_suitability, get_reaction_risk,
│   │                           # find_dupes, check_routine, explain_prediction
│   ├── chat.py                 # LLM + RAG + memory + guardrails + climate tips
│   └── quality.py              # photo quality gate + ITA
├── reports/                    # figures, model card, data card, user study, report, slides
└── README.md
```

---

## 10. Build Schedule

With every module, the full plan is about **16–18 hours** of work. Follow the **Core track** for a one-day submission, and add the **Extended track** if you have more time (or present it as Phase 2).

### Core track — Day 1 (~11 hrs)
| Time | Task | Output |
|---|---|---|
| 0:00 – 1:45 | M1: clean, remove leakage, INCI parsing, **function groups, position weights**, bias filter | Feature tables |
| 1:45 – 3:15 | M2 + M3: LightGBM, grouped CV, baselines, **calibration**, SHAP, ablation | AUROC + calibration plots, SHAP |
| 3:15 – 4:30 | M4: reaction flags + negation, **ROR/PRR + within-category comparison + BH** | Signal table |
| 4:30 – 5:15 | M5 + M5b: dupes + Hit@10; **routine conflict rules** | Recommender metrics, checker |
| 5:15 – 6:30 | M6: ViT fine-tune (in background) + Grad-CAM + basic quality gate | Skin model |
| 6:30 – 7:30 | M7: FAISS, function calling, guardrails, profile memory | Working chat |
| 7:30 – 9:00 | M9: Streamlit app | Live demo |
| 9:00 – 11:00 | Report + slides + demo recording | Submission |

### Extended track — Day 2 / Phase 2 (~6 hrs)
| Task | Module |
|---|---|
| Abstention + conformal prediction, cold-start breakdown | M2 |
| Counterfactual explanations | M3 |
| Purging vs. breakout split; zero-shot reaction classifier; hand-label validation | M4 |
| ITA skin-tone estimation + image fairness + photo/self-report agreement | M6 / M8 |
| Climate-aware tips + ₹ budget filters | M7 / M9 |
| Chat groundedness evaluation (30 questions) | M7 |
| User study (SUS + trust) | M10 |
| Model card + data card | M10 |

**If time runs short, cut in this order:** acne severity → zero-shot classifier → conformal prediction → K-Means clusters → climate tips → image fairness. Never cut leakage removal, grouped CV, calibration or ROR/PRR; those carry the rigor marks.

---

## 11. Hero Demo Story
**"Riya, 21, Delhi: oily, acne-prone skin, ₹1,500 budget, December."**
1. **Skin Scan:** uploads a selfie → quality check passes → *Oily (82%)* with Grad-CAM on the T-zone.
2. **Product Check:** a popular face oil → *31% suitable for oily skin*; SHAP: comedogenic oils ↓, fragrance ↓; counterfactual: fragrance-free would score 44%.
3. **Reaction risk:** an ROR signal for breakouts in oily skin, with 3 real review snippets.
4. **Find Dupes:** a niacinamide gel serum → *74% suitable*, saves ₹1,100.
5. **My Routine:** adds her retinol night cream → conflict warning with her BHA toner → suggests alternating nights.
6. **Ask SkinSense:** "Is this okay for Delhi winter?" → grounded answer + humectant tip + review citations.

---

## 12. Risks & Mitigations
| Risk | Mitigation |
|---|---|
| Data leakage inflates scores | Drop rating-derived features; GroupKFold by product |
| Class imbalance | Class weights; report AUROC/F1/PR-AUC, not accuracy |
| Overconfident probabilities | Isotonic calibration + abstention band |
| Spurious ingredient–reaction links | Within-category comparison, skin-type stratification, minimum support, BH correction, CIs |
| Keyword flags misread context | Negation rules, purging split, manual validation sample |
| Incentivized-review bias | Flag/drop free-product reviews; sensitivity check with and without them |
| Noisy skin-image labels | Pretrained ViT, augmentation, quality gate, user confirmation, honest reporting |
| Chatbot hallucination | Function calling + RAG; answer only from tool outputs; groundedness evaluation |
| CosIng name mismatches | Fuzzy matching + manual mapping for top-100 ingredients |
| Colab RAM/GPU limits | Sample reviews; checkpoints; small ViT / EfficientNet-B0 |

---

## 13. Ethics, Privacy & Safety
- **Not medical advice:** clear disclaimer; the chatbot redirects symptoms and conditions to a dermatologist.
- **Privacy:** uploaded images are processed in memory, never stored; the user study collects no images.
- **Fairness:** both models are audited across skin tones; gaps are reported openly.
- **Transparency:** every recommendation shows SHAP reasons, calibrated confidence and real review evidence; the app abstains when unsure.
- **No sponsored bias:** rankings are based only on suitability, reaction risk and price.
- **Responsible signals:** reaction signals are described as statistical associations, not proof that an ingredient causes harm.

---

## 14. Limitations
- Reviews are self-reported and come from Sephora's mostly-US customer base.
- Ingredient–reaction signals are associations, even with confounding adjustments.
- Ingredient position is only a rough proxy for concentration.
- Photo-based skin typing is sensitive to lighting, makeup and camera quality.
- Public skin-image datasets under-represent darker skin tones.
- The user study sample is small.

---

## 15. Future Work
- Indian product data (Nykaa) and Hindi/Hinglish chat.
- Acne severity, pigmentation and wrinkle analysis from images.
- Causal inference (propensity matching) for ingredient effects.
- Weather-API-driven recommendations.
- Longitudinal skin tracking from repeated photos.
- Larger, more diverse user study.

---

## 16. Deliverables Checklist
- [ ] Cleaned dataset, lookup tables (CosIng, comedogenic, conflict rules) + data card
- [ ] Calibrated suitability model with baselines, ablation, SHAP, counterfactuals, abstention
- [ ] Cosmetovigilance results: validated reaction flags + ROR/PRR signal table
- [ ] Dupe recommender (Hit@10 / NDCG@10) + routine conflict checker
- [ ] ViT skin model with quality gate, Grad-CAM and ITA fairness results
- [ ] Grounded AI chat advisor with memory, guardrails and groundedness evaluation
- [ ] Fairness audit (product + image models)
- [ ] User study results (SUS + trust)
- [ ] Model card
- [ ] Streamlit app (live demo + screen recording of the hero story)
- [ ] Final report + slides
- [ ] GitHub repo with README

---

## 17. Expected Scores After All Refinements
| Parameter | Before | After |
|---|---|---|
| Fits "ML prediction" brief | 4 | 10 |
| Novelty | 4 | 9.5 |
| Technical depth | 4 | 9.5 |
| Evaluation rigor | 3 | 9.5 |
| Data quality | 8 | 9 |
| Demo appeal | 8 | 10 |
| Capstone / research level | 4 | 9.5 |
| Doable in one day | 9 | 6 (Core track) · full plan needs ~2 days |
