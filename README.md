# SkinSense v3
**An Explainable, Personalized Skincare Intelligence System**

SkinSense combines **ingredient-aware consumer-preference prediction**, **contextual review intelligence**, **statistical adverse-reaction signal detection (cosmetovigilance)** and **constraint-based routine optimisation**. Every output comes with an **evidence confidence** level, and recommendations adapt to the user's own feedback.

It does not diagnose skin or guarantee product safety. It learns preference patterns from reviews, surfaces ingredient and review evidence, flags statistical reaction signals, and says when it doesn't have enough evidence.

> 4th-year capstone · Machine Learning · Not medical advice

**Live demo:** https://skinsense-jxymvmxb2ch3b8tgozufzm.streamlit.app/ (free hosting sleeps when idle; the first load can take a minute)

---

## Run it (no dataset needed)
```bash
pip install -r requirements-dev.txt   # requirements.txt is the lean list used by the live app
python run.py demo          # simulate → train everything (~1 min) → open the app
```
On Windows, double-click **`run_demo.bat`**; on macOS/Linux run **`./run_demo.sh`**. For real data, put the Kaggle CSVs in `data/raw/` and run `python run.py train --data-dir data/raw`; the app switches to that model automatically.

| Command | What it does |
|---|---|
| `python run.py demo [--rebuild] [--products N --users N]` | Simulate → train → launch app |
| `python run.py app` | Launch app (real bundle if trained, else demo) |
| `python run.py train --data-dir data/raw [--sample 200000]` | Full pipeline on Kaggle data |
| `python run.py simulate --out data/simulated` | Generate simulated CSVs only |
| `python run.py eval-chat` | Chat groundedness + guardrails |
| `python run.py test` | 42 automated tests (~50 s) |
| `python run.py train-vit --data-dir data/skin_images` | Optional ViT skin-type model (GPU) |
| `python run.py import-nykaa --reviews ... --products ...` | Add Nykaa reviews to the training data |
| `python run.py import-purplle --file ... [--nykaa ...]` | Add the Indian skincare (Purplle) catalogue |
| `python run.py import-india --ecom ... --nykaa ...` | Older importer for the e-commerce cosmetics dataset |
| `python run.py fetch-images [--from-links] [--from-file CSV] [--limit N]` | Product photos |
| `python run.py status` | What the app has: products, Indian products, photos, shop links |
| `python run.py train-concerns --data-dir ... [--check]` | Face-concern model (acne, spots, pores, ...) |

Colab: `notebooks/SkinSense_Colab.ipynb`.

---

## Research framing
**Primary question:** can ingredient-level, product-level and review-derived features improve consumer-preference prediction and personalised skincare decision support, especially for products **unseen during training**?

1. Do ingredient-function features add predictive value beyond brand, category and price? → *ablation*
2. Do ingredient-function associations vary across self-reported skin profiles? → *effects by skin type*
3. Can contextual review NLP extract useful experience and adverse-reaction signals? → *Review Intelligence + cosmetovigilance*
4. Can constraint-based optimisation produce useful routines under budget and preferences? → *Routine Optimizer*
5. How do calibration, uncertainty communication and feedback personalisation affect usefulness and trust? → *Confidence Engine, feedback study, user study*

---

## System
```
User profile & constraints ─► Preference prediction ─┐
                               Review Intelligence NLP ├─► Evidence Confidence Engine ─┐
                               Cosmetovigilance ───────┘                               ├─► Routine & dupe optimisation ─► Explainable recommendations
                               Ingredient Knowledge Graph ─────────────────────────────┘                                     │            │
                               ▲                                                                                              ▼            ▼
                               └──────────── Personalized Feedback Learning ◄─────────── User feedback              Grounded AI advisor
```

| Module | What it does | Key methods |
|---|---|---|
| **Data & features** | INCI parsing, ~35 function groups, concentration (order) weighting, value per mL | Leakage removal, incentivized-review filter, size parsing |
| **Preference model** | P(user with skin type X would recommend product) | LightGBM, **product-grouped split (cold-start)**, 5 baselines, isotonic calibration, probabilities capped at 2–98% |
| **Evidence Confidence Engine** | High / Medium / Low confidence + reasons | **Bootstrap ensemble** (model), review counts (data), **ingredient-mapping completeness** (input), **OOD distance** (distribution), decision margin; **risk-coverage** evaluation |
| **Review Intelligence NLP** | Aspects: effectiveness, texture, application, value, duration, context, reaction | Rule lexicons + sentence polarity with negation, **personal vs hypothetical / second-hand** statements, TF-IDF + LR multi-label model, per-aspect P/R/F1 |
| **Cosmetovigilance** | Ingredient-group reaction signals | ROR, PRR, **Mantel-Haenszel within category** (confounding by indication), Benjamini-Hochberg |
| **Routine Optimizer** | Best routine under budget, steps, required categories, avoidances, owned products, conflicts | **0-1 integer program (scipy MILP / HiGHS)** vs greedy vs popularity; overload screening |
| **Feedback Learning** | Re-ranks for *you* from "worked / no effect / didn't meet / discomfort" | **Bayesian linear preference updating** over function groups; inspect, undo, reset; offline simulated study |
| **Ingredient Knowledge Graph** | Products–ingredients–functions–categories–reactions–skin profiles | **NetworkX**; similarity explanations, ingredient look-up, function search |
| **Formulation & value** | Compare two ingredient lists; cost per 10 mL | Jaccard, concentration-weighted similarity, function diff |
| **Dupes** | Cheaper, ingredient-similar products | IDF-weighted content + co-liked + popularity, weights tuned on held-out users |
| **Grounded chat** | Answers via 12 tools + review RAG | Function calling (any OpenAI-compatible API) or offline advisor; guardrails |
| **Fairness** | Gaps by skin tone | AUROC / ECE by group |
| Skin scan | Skin type + visible concerns from a face photo | Quality gate, ViT / heuristic, CIELAB concern screening or multi-label CNN, ITA |

Modules new in v3: Confidence Engine, Review Intelligence, Routine Optimizer, Feedback Learning, Knowledge Graph. Removed or demoted: K-Means clustering (cut), climate tips (chat extra only), counterfactuals (kept, labelled as model associations, not causal effects).

---

## Accounts, Simple mode and Expert mode
Opening the site shows **Log in / Create account** (or *Continue without an account*). Each account keeps its skin type,
budget, routine and ratings in `data/users.db` (passwords stored only as salted PBKDF2-SHA256 hashes; the file is
git-ignored). A refresh keeps you signed in for 30 days.

**Simple mode** (default) has five pages; Get started asks 7 skin-type questions, can double-check them with a face photo (answers count most, since lighting can make skin look oily) and optionally asks age, sex and breakout pattern to flag breakouts that may be hormonal. Products can be filtered by brand origin: Indian, Korean or international brands sold in India. Check a product searches every product by name, brand or ingredient. The five pages are: **Get started** (skin type by answer, quiz or face photo; concern; product type;
plain-language picks), **Skin scan**, **Check a product**, **My routine** and **Ask SkinSense**. Turn on **Expert mode** in the
sidebar for every analysis page below.

## Skin scan
Upload a face photo: a quality gate (face found, light, sharpness measured at a fixed size on the face), a skin-type
suggestion (ViT if trained, else shine/texture estimate) and a **"What we noticed"** card of visible concerns with a level and
a "Find products for ..." button.
- Without a trained model, concerns come from image measurements in CIELAB relative to the person's own skin tone
  (red bumps, dark spots, redness, uneven tone, dark circles, shine), with the spots circled on the photo.
- With `python run.py train-concerns`, a multi-label CNN trained on the Roboflow **Face Skin Problems** dataset (acne,
  dark spots, dry skin, enlarged pores, eye bags, oily skin, redness, wrinkles) is used instead; per-concern AUROC / F1 go to
  `reports/concern_model.json`. Needs `pip install -r requirements-vision.txt`.
A screening of what is visible in the photo, not a diagnosis.

## Full setup with real data (in this order)
| Step | Command | Data |
|---|---|---|
| 1. Sephora (main training data) | put the Kaggle CSVs in `data/raw/` | [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) |
| 2. Nykaa reviews (Indian buyers) | `python run.py import-nykaa --reviews data/raw_india/nyka_top_brands_cosmetics_product_reviews.csv --products data/raw_india/nyka_popular_brands_products_2022_10_16.csv` | [Nykaa reviews](https://www.kaggle.com/datasets/jithinanievarghese/cosmetics-and-beauty-products-reviews-top-brands) + [Nykaa products](https://www.kaggle.com/datasets/jithinanievarghese/nykaa-popular-brands-cosmetics-beauty-products) |
| 3. Train on Sephora + Nykaa | `python run.py train` | prints AUROC separately for Sephora and Nykaa |
| 4a. Nykaa catalogue (Indian, Korean and international brands, with photos, MRP, links) | `python run.py import-catalogue --nykaa data/raw_india/nyka_popular_brands_products_2022_10_16.csv` | the Nykaa products file |
| 4b. Full ingredient lists + photos (optional, recommended) | `python run.py import-catalogue --obf data/raw_india/en.openbeautyfacts.org.products.csv.gz` | [Open Beauty Facts export](https://static.openbeautyfacts.org/data/en.openbeautyfacts.org.products.csv.gz) (CC BY-SA) |
| 4c. Any shop export (e.g. Tira) | `python run.py import-catalogue --shop <export.csv> --store Tira` | brand, name, price, image, link columns; products already in the app get the shop as an extra priced link |
| 4d. Sephora photos by product id | `python run.py fetch-images --from-file <sephora export with productId + heroImage>.csv` | joins exactly on Sephora's product id |
| 4e. Indian catalogue (Purplle) | `python run.py import-purplle --file "data/raw_india/<file>.csv" --nykaa data/raw_india/nyka_popular_brands_products_2022_10_16.csv --show` | [Indian skincare dataset](https://www.kaggle.com/datasets/arushin4/indian-skincare-dataset) |
| 5. Product photos | `python run.py fetch-images --from-links`, then `python run.py fetch-images --from-file data/raw_india/nyka_popular_brands_products_2022_10_16.csv --from-file "data/raw_india/<purplle file>.csv"`, then `python run.py fetch-images --limit 300` | Nykaa / Purplle links; the same products' photos reused for Sephora items sold in India; Open Beauty Facts (CC BY-SA) |
| Check | `python run.py status` | products, Indian products, photos and shop links per source |
| 6. Face-concern model (optional) | `python run.py train-concerns --data-dir data/raw_face/face-skin-problems --check`, then without `--check` | [Face Skin Problems](https://universe.roboflow.com/dental-caries-mlx7r/face-skin-problems-acnes-collapse) (COCO JSON export) |
| 7. Run | `python run.py app` | |

How the Indian data is used:
- **Nykaa reviews** are added to training: skin type is extracted from the review text ("I have oily skin"), 4-5 stars =
  liked, and key ingredients come from the product title (Nykaa has no ingredient lists). Every Nykaa review is kept when
  Sephora is sampled.
- **Purplle products** are scored by the trained model without retraining. Their listed skin types are shown on the card
  ("Listed for") and compared with the model's predictions (AUROC printed by the import). Products whose ingredients are
  unknown are shown with "not enough information".
- **Indian brands only** in Get started filters to these products, falling back to lower-confidence picks when needed.
- Your own products: copy `data/lookups/india_products_template.csv` into `data/extra/` and fill in one row per product.

## Where to buy, reviews and cheaper Indian options
- **Where to buy:** the product's own shop page with its listed price when the data has one (Nykaa, Purplle), then search
  links to Nykaa, Amazon India, Tira, Purplle, Flipkart and Myntra (and Sephora US for Sephora items), which open the shop's
  current price. Listed prices come from the datasets and may be out of date.
- **Reviews:** real reviews (Sephora and Nykaa) under every product, same skin type first, mixing praise and criticism.
  Catalogue-only products (Purplle) say "No reviews yet".
- **Real photos only:** with real data, Simple mode shows only products that have a real photo (Expert mode shows all).
- **Cheaper Indian options:** Indian listings usually name only the key actives, so besides the full-formula dupe finder,
  Check a product lists cheaper Indian products of the same type sharing the same key actives (e.g. niacinamide, zinc).
  `fetch-images` also collects full ingredient lists from Open Beauty Facts where they exist; re-run `import-nykaa` and
  `train` afterwards to use them for Nykaa products (Purplle products use them on restart).

## Product photos
The Sephora data has no images, so products without a photo show an illustration. Photos come from, in order: files in
`data/images/<product_id>.jpg`, links in `data/lookups/product_images.csv`, or the uploader on a product page.
`fetch-images` fills `data/images/` (credit: Open Beauty Facts, CC BY-SA; sources in `data/lookups/image_sources.csv`).

## App, Expert mode (11 pages)
For you (personalised picks) · Product Check (preference match, confidence + reasons, review aspects, value, reaction evidence) · Compare (+ formulation diff) · Dupes (+ why similar) · **Routine Builder** (optimiser + screening + conflict check) · **My Feedback** (learned preferences, undo/reset) · **Ingredient Explorer** (knowledge graph) · Ask SkinSense · Insights · Simulation Lab · Skin Scan (experimental)

Sidebar personas (Riya, Arjun, Meera, Kabir) load a full profile in one click for presentations.

---

## Results on the simulated demo (known ground truth)
| Component | Result |
|---|---|
| Preference model, unseen products | AUROC **0.621** (logistic reg. 0.605, category × skin avg 0.539) |
| Calibration (ECE) | 0.290 → **0.011** |
| **Confidence Engine**: accuracy at 100% → 50% coverage | **67.2% → 85.5%** |
| Accuracy by confidence level | High **81.7%** · Medium 46.2% · Low 29.2% |
| **Review NLP** aspect macro-F1 (rules / TF-IDF+LR) | 0.965 / 1.000 *(template text: upper bound)* |
| Personal-reaction detection P / R | 1.00 / 1.00 *(hypothetical & second-hand statements excluded)* |
| Reaction signals recovered / false on null ingredients | **11/12** / 0/12 |
| Ingredient-effect recovery (Spearman ρ) | 0.76 |
| **Routine Optimizer** (80 scenarios): requirements met | MILP **96%** · greedy 79% · popularity 78% (all hard constraints 100%) |
| Utility vs optimum | greedy 69% · popularity 71% |
| **Feedback learning** NDCG@10 (0 → 20 feedback items) | **0.679 → 0.762** |
| **Knowledge graph** | 1,316 nodes · 23.7k edges · similar-product neighbours in same category 98% |
| Dupe recommender Hit@10 | tuned hybrid 0.042 vs popularity 0.033, random 0.007 |
| Full pipeline runtime (CPU) | ~41 s (177k-review scale: ~1–2 min) |

AUROC of about 0.6–0.7 is expected, because whether one person recommends a product is noisy. The value is in calibrated probabilities, confidence-aware decisions and the extracted evidence. Simulated review text is template-based, so the NLP scores are an upper bound. For a real benchmark, annotate `reports/review_annotation_sample.csv` (and the reaction validation sample).

---

## Structure
```
SkinSense/
├── run.py · run_demo.sh · run_demo.bat
├── app/app.py                         Streamlit app (11 tabs)
├── src/skinsense/
│   ├── pipeline.py  demo.py  simulate.py          training pipeline, demo builder, simulator (+ gold labels)
│   ├── data_prep.py  formulation.py               features, value per mL, formulation diff
│   ├── suitability.py  confidence.py  explain.py  preference model, Evidence Confidence Engine, explanations
│   ├── review_intel.py  cosmetovigilance.py       Review Intelligence NLP, reaction signals
│   ├── optimizer.py  routine.py  recommender.py   routine MILP, conflicts & screening, dupes
│   ├── feedback.py  knowledge_graph.py            Bayesian personalisation, NetworkX KG
│   ├── engine.py  chat.py  rag.py                 tool layer, grounded advisor, retrieval
│   ├── fairness.py  skin_image.py  concern_model.py  metrics.py  config.py
│   ├── accounts.py  plain.py  catalog_extra.py         log in, plain-language layer, extra catalogues
│   └── import_nykaa.py  import_purplle.py  import_india.py  fetch_images.py
├── scripts/   train.py · train_vit.py · eval_chat.py · sus_score.py
├── data/lookups/  function_groups.csv · conflict_rules.csv · reaction_lexicon.csv
├── docs/      V3_UPGRADES.md · PROJECT_PLAN.md · MODEL_CARD.md · USER_STUDY.md
├── notebooks/SkinSense_Colab.ipynb
└── tests/     42 tests incl. simulation recovery, app smoke tests, importers, accounts
```

## LLM chat (optional)
Copy `.env.example` and set `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` (Groq and Gemini have free tiers). Without a key, the offline advisor uses the same tools.

## Data
Sephora Products and Skincare Reviews, Nykaa reviews and products, Indian skincare dataset (all Kaggle), Roboflow Face Skin Problems, Open Beauty Facts photos (CC BY-SA). Ingredient functions are curated from EU CosIng. Demo data is fully simulated with fictional brands. Check each dataset's licence and credit it in the report.

## Ethics & boundaries
Preference prediction, not diagnosis. Reaction signals and ingredient associations are statistical, not causal. Feedback records subjective experience and never infers allergies. Optimisation is a decision aid, not medical advice. Photos are processed in memory and never stored. Fairness gaps across skin tones are reported.
