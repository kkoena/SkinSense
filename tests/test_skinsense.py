"""Tests: `python run.py test` or `pytest -q` (uses a small simulated dataset, ~30 s)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))

from skinsense import cosmetovigilance as CV           # noqa: E402
from skinsense.data_prep import parse_inci, load_function_groups, ingredient_groups  # noqa: E402


def test_parse_inci_handles_lists_headers_and_percentages():
    raw = str(["Mini size:", "Water, Glycerin, Niacinamide 5%, Fragrance (Parfum), Linalool."])
    assert parse_inci(raw) == ["water", "glycerin", "niacinamide", "fragrance (parfum)", "linalool"]


def test_function_groups_avoid_false_matches():
    rules = load_function_groups()
    assert "bha" in ingredient_groups("salicylic acid", rules)
    assert "bha" not in ingredient_groups("ethylhexyl salicylate", rules)
    assert "uv_filter" in ingredient_groups("ethylhexyl salicylate", rules)
    assert "retinoid" in ingredient_groups("retinyl palmitate", rules)


@pytest.mark.parametrize("text,expected", [
    ("This broke me out so badly.", True),
    ("No breakouts at all, love it!", False),
    ("It cleared my breakouts in a week.", False),
    ("Great for acne-prone skin, didn't irritate me.", False),
    ("It burned and stung on application.", True),
    ("Some purging at first, then clear skin.", False),
])
def test_reaction_flags(text, expected):
    f = CV.flag_text(text, CV.load_lexicon())
    assert any(f.get(t) for t in ["breakout", "irritation", "allergy"]) == expected


def test_mantel_haenszel_matches_crude_for_single_stratum():
    a, b, c, d = 40, 60, 20, 80
    mh, lo, hi, p = CV.mantel_haenszel([(a, b, c, d)])
    assert mh == pytest.approx((a * d) / (b * c))
    assert lo < mh < hi and p < 0.01


def test_benjamini_hochberg():
    q = CV.benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.5]))
    assert q[0] == pytest.approx(0.04) and q[3] == pytest.approx(0.5)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    from skinsense.pipeline import main
    from skinsense.simulate import simulate
    data = simulate(tmp_path_factory.mktemp("raw"), n_products=500, n_users=5000, seed=3)
    out = tmp_path_factory.mktemp("out")
    b = main(["--data-dir", str(data), "--reports", str(out / "r"), "--models", str(out / "m"),
              "--bundle-name", "demo_bundle.joblib", "--demo"])
    return b, out


def test_pipeline_beats_baselines_and_calibrates(bundle):
    b, _ = bundle
    res = b["results"]["suitability"]
    assert res["skinsense_calibrated"]["auroc"] > res["baseline_majority"]["auroc"] + 0.03
    assert res["skinsense_calibrated"]["ece"] < res["skinsense_uncalibrated"]["ece"]
    ab = res["abstention"]
    assert ab["decision_accuracy_answered"] >= ab["decision_accuracy_all"]


def test_simulation_ground_truth_recovered(bundle):
    b, _ = bundle
    sv = b["results"]["simulation_validation"]
    assert sv["reaction_signals"]["recall"] >= 0.6
    assert sv["reaction_signals"]["false_signals_on_null_groups"] <= 1
    assert sv["suitability_effects"]["spearman_true_vs_estimated"] > 0.4


def test_engine_tools(bundle):
    from skinsense.engine import SkinSenseEngine
    _, out = bundle
    e = SkinSenseEngine(out / "m" / "demo_bundle.joblib")
    pid = e.products.index[0]
    s = e.predict_suitability(pid, "oily")
    assert 0 < s["p_suitable"] < 1 and e.is_demo
    assert "drivers" in e.explain_prediction(pid, "dry")
    assert "risk_level" in e.get_reaction_risk(pid, "dry")
    assert "dupes" in e.find_dupes(pid, "oily")
    assert e.top_picks("oily", n=3)
    assert len(e.compare(list(e.products.index[:2]), "dry")) == 2


def test_chat_guardrails_and_grounding(bundle):
    from skinsense.chat import Advisor
    from skinsense.engine import SkinSenseEngine
    _, out = bundle
    e = SkinSenseEngine(out / "m" / "demo_bundle.joblib")
    a = Advisor(e)
    assert a.ask("I'm pregnant, can I use retinol?")["mode"] == "guardrail"
    assert a.ask("Who won the cricket match?")["mode"] == "guardrail"
    name = e.products.loc[e.products.index[0], "product_name"]
    r = a.ask(f'I have dry skin. Should I buy "{name}"? Any cheaper dupe?')
    assert r["tool_calls"] and r["mode"] == "offline"
    r = a.ask("Can I use retinol together with a glycolic acid toner?")
    assert "Better not at the same time" in r["answer"] and "pts" not in r["answer"]   # plain words (Simple mode)
    assert "retinoid" not in r["answer"].lower()
    r = a.ask("Should I use salicylic acid and vitamin C serum together?")
    assert r["answer"].startswith("**Yes, but not at the same time") and "morning" in r["answer"]
    a.simple = False                                                                   # Expert mode keeps detail
    assert "retinoid + aha" in a.ask("Can I use retinol together with a glycolic acid toner?")["answer"]


def test_app_runs_end_to_end(bundle, monkeypatch):
    """Render every page with a fake Streamlit, then click a product card's View button."""
    import io
    import runpy
    from PIL import Image
    from streamlit_stub import make_stub
    _, out = bundle
    monkeypatch.setenv("SKINSENSE_BUNDLE", str(out / "m" / "demo_bundle.joblib"))
    img = np.clip(np.full((300, 240, 3), (210, 160, 130), np.float32)
                  + np.random.default_rng(0).normal(0, 12, (300, 240, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO(); Image.fromarray(img).save(buf, format="PNG"); buf.seek(0)
    pages = ["For you", "Product check", "Compare", "Dupes", "Routine builder", "My feedback", "Ingredients",
             "Ask SkinSense", "Insights", "Simulation lab", "Skin scan"]
    monkeypatch.setenv("SKINSENSE_USERS_DB", str(out / "users_e2e.db"))
    state = {"guest": True}

    def run(script):
        st = make_stub(script)
        st.session_state.update(state)
        monkeypatch.setitem(sys.modules, "streamlit", st)
        try:
            runpy.run_path(str(ROOT / "app" / "app.py"), run_name="__main__")
        except st.StopApp:
            pass
        state.clear(); state.update(st.session_state)
        assert not [c for c in st.calls if c[0] == "error"]
        return st

    # Simple mode (default): guided start with the skin quiz, product check, routine, ask
    st = run({"s_know": "Not sure, help me find out", "s_quiz0": "Shiny all over", "s_concern": "Breakouts & acne"})
    assert state["skin_type"] == "oily"
    buf.seek(0)
    st = run({"s_know": "Upload a photo of my face", "upload": buf})     # photo option renders without errors
    assert any("What we noticed" in str(c) for c in st.calls)
    buf.seek(0)
    st = run({"s_know": "Not sure, help me find out", "s_quiz0": "Shiny all over", "s_concern": "Breakouts & acne"})
    det = next(c[2] for c in st.calls if c[0] == "button" and str(c[2]).startswith("s_det_"))
    run({("button", det): True})
    assert state["page_s"] == "Check a product" and state["check"] == det.replace("s_det_", "")
    for pg in ["My routine", "Ask SkinSense", "Skin scan"]:
        run({"page_s": pg, "chat": "What is niacinamide?"})
    # Expert mode: every page
    for pg in pages:
        st = run({"expert": True, "page": pg, "chat": "I have oily skin. Recommend a serum.", "upload": buf})
    st = run({"expert": True, "page": pages[1]})
    assert any(c[0] == "metric" for c in st.calls)
    st = run({"expert": True, "page": pages[0]})
    view = next(c[2] for c in st.calls if c[0] == "button" and str(c[2]).startswith("fy_view_"))
    run({"expert": True, ("button", view): True})
    assert state["page"] == pages[1] and state["check"] == view.replace("fy_view_", "")


# ----------------------------------------------------------------------------- v3 modules

def test_hypothetical_and_secondhand_reactions_are_not_personal():
    lex = CV.load_lexicon()
    for t in ["Some people say it can break you out.", "My sister said it gave her a rash, but I was fine.",
              "If you have sensitive skin it might sting a little."]:
        assert not any(CV.flag_text(t, lex).get(k) for k in ("breakout", "irritation", "allergy")), t
    assert CV.flag_text("My skin started breaking out after three days.", lex).get("breakout")


def test_review_aspects_rules():
    from skinsense.review_intel import rule_aspects
    asp, pol = rule_aspects("Way too sticky. Overpriced for such a tiny size. After two weeks I noticed a difference.")
    assert {"texture", "value", "duration"} <= asp
    assert pol["texture"] < 0 and pol["value"] < 0


def test_review_nlp_and_confidence_results(bundle):
    b, _ = bundle
    rn = b["results"]["review_nlp"]
    assert rn["rules"]["macro_f1"] > 0.8 and rn["reaction_detector"]["precision"] > 0.9
    conf = b["results"]["confidence"]
    curve = [r["accuracy"] for r in conf["risk_coverage"]]
    assert curve[-1] > curve[0]                      # accuracy rises as low-confidence cases are set aside
    assert {"confidence", "confidence_reasons"} <= set(b["suitability"].columns)


def test_routine_optimizer(bundle):
    from skinsense.engine import SkinSenseEngine
    _, out = bundle
    e = SkinSenseEngine(out / "m" / "demo_bundle.joblib")
    r = e.build_routine("oily", 6000, 4, ["Cleansers", "Moisturizers"], ["fragrance"], compare=True)
    assert r["feasible"] and r["total_cost_inr"] <= 6000 and len(r["steps"]) <= 4
    assert not any("fragrance" in e.optimizer.groups[s["product_id"]] for s in r["steps"])
    assert r["total_utility"] >= r["greedy_comparison"]["total_utility"] - 1e-9
    ev = pd.DataFrame(b_ := bundle[0]["results"]["routine_optimizer"]).set_index("method")
    assert ev.loc["milp", "constraint_satisfaction"] == 1.0
    assert ev.loc["milp", "mean_utility"] >= ev.loc["greedy", "mean_utility"]


def test_feedback_learning(bundle):
    from skinsense.engine import SkinSenseEngine
    b, out = bundle
    fl = pd.DataFrame(b["results"]["feedback_learning"])
    assert fl["ndcg@10"].iloc[-1] > fl["general_ndcg@10"].iloc[-1]
    e = SkinSenseEngine(out / "m" / "demo_bundle.joblib")
    prof = e.new_profile()
    G = e.groups_matrix
    liked = [p for p in G.index if G.loc[p].get("humectant", 0) > 0][:3]
    for p in liked:
        prof.add(p, "worked")
    w = prof.weights(G).set_index("group")["weight"]
    assert w["humectant"] > 0
    prof.reset()
    assert not prof.feedback


def test_knowledge_graph_and_formulation(bundle):
    from skinsense.engine import SkinSenseEngine
    _, out = bundle
    e = SkinSenseEngine(out / "m" / "demo_bundle.joblib")
    info = e.ingredient_info("salicylic acid")
    assert "bha" in info["functions"] and info["n_products"] > 0
    a, b2 = e.products.index[:2]
    fc = e.compare_formulations(a, b2)
    assert 0 <= fc["jaccard"] <= 1 and "graph" in fc
    assert e.value(a)["price_per_10ml_inr"] > 0


def test_plain_language_and_photos(bundle, tmp_path, monkeypatch):
    import io
    from PIL import Image
    from skinsense import engine as EN
    from skinsense import plain as P
    _, out = bundle
    monkeypatch.setattr(EN, "IMAGE_DIR", tmp_path)
    e = EN.SkinSenseEngine(out / "m" / "demo_bundle.joblib")
    assert P.quiz_result(["dry", "normal", "dry"]) == "dry"
    picks = P.recommend(e, "dry", "Redness & sensitivity", None, 6000, sensitive=True, n=3)
    assert len(picks) and not any(e.optimizer.groups[p] & P.SENSITIVE_AVOID for p in picks.index)
    ex = P.explain(e, picks.index[0], "dry")
    assert ex["verdict"] and ex["risk_text"] and ex["confidence_words"]
    assert all(ord(ch) < 0x2600 for ch in ex["verdict"] + ex["risk_text"] + ex["confidence_words"])  # no emoji
    pid = picks.index[0]
    assert e.image_src(pid) is None
    buf = io.BytesIO(); Image.new("RGB", (60, 80), (200, 120, 150)).save(buf, format="PNG")
    e.save_image(pid, buf.getvalue())
    assert e.image_src(pid).startswith("data:image/jpeg;base64,")


def test_extra_catalogue_is_scored_without_retraining(bundle, tmp_path, monkeypatch):
    from skinsense import catalog_extra as CE
    from skinsense import plain as P
    from skinsense.engine import SkinSenseEngine
    _, out = bundle
    (tmp_path / "india.csv").write_text(
        "brand,product_name,category,price_inr,size,ingredients,country\n"
        'Test Brand A,Calm Niacinamide 5% Serum,serum,549,30 ml,"Aqua, Niacinamide, Glycerin, Panthenol, '
        'Centella Asiatica Extract, Sodium Hyaluronate, Phenoxyethanol",India\n'
        'Test Brand B,Oil Control Face Wash,Face Wash,299,100 ml,"Aqua, Sodium Cocoyl Isethionate, Salicylic Acid, '
        'Glycerin, Zinc PCA, Phenoxyethanol",India\n')
    monkeypatch.setattr(CE, "EXTRA_DIR", tmp_path)
    e = SkinSenseEngine(out / "m" / "demo_bundle.joblib")
    assert e.extra_info == {"products": 2, "error": None}
    ids = [p for p in e.products.index if str(p).startswith("IN-")]
    assert e.products.loc[ids, "secondary_category"].tolist() == ["Treatments", "Cleansers"]
    s = e.predict_suitability(ids[0], "dry")
    assert 0 < s["p_suitable"] < 1 and "No reviews yet" in s["confidence_reasons"]
    assert set(e.products.loc[ids, "country"]) == {"International"}     # unknown brands bought in India
    picks = P.recommend(e, "oily", "Breakouts & acne", None, 5000, origin="International", n=5)
    assert set(picks.index) <= set(ids) and len(picks)
    assert "bha" in e.ingredient_info("salicylic acid")["functions"]
    assert e.compare_formulations(ids[0], ids[1])["jaccard"] >= 0
    # a broken CSV is skipped (and reported); valid files still load
    (tmp_path / "broken.csv").write_text("brand,name\nX,Y\n")
    e2 = SkinSenseEngine(out / "m" / "demo_bundle.joblib")
    assert "broken.csv" in e2.extra_info["error"] and e2.extra_info["products"] == 2


def test_import_india_converter(tmp_path):
    import pandas as pd
    from skinsense.import_india import convert_ecom, match_nykaa
    pd.DataFrame([
        {"Product_name": "Minimalist 10% Niacinamide Face Serum (30 ml)", "Website": "Amazon", "Brand": "Minimalist",
         "Category": "Skincare", "Subcategory": "Serum", "Price": "₹599",
         "Ingredients": "Aqua, Niacinamide, Pentylene Glycol, Zinc PCA, Xanthan Gum, Phenoxyethanol"},
        {"Product_name": "Minimalist 10% Niacinamide Face Serum 30ml", "Website": "Flipkart", "Brand": "Minimalist",
         "Category": "Skincare", "Subcategory": "Serum", "Price": "599",
         "Ingredients": "Aqua, Niacinamide, Pentylene Glycol, Zinc PCA, Xanthan Gum, Phenoxyethanol"},
        {"Product_name": "Lakme Matte Foundation", "Website": "Amazon", "Brand": "Lakme", "Category": "Face",
         "Subcategory": "Foundation", "Price": "499", "Ingredients": "Aqua, Cyclopentasiloxane, Titanium Dioxide, Talc"},
        {"Product_name": "CeraVe Cream", "Website": "Ulta", "Brand": "CeraVe", "Category": "Skincare",
         "Subcategory": "Moisturizer", "Price": "$19", "Ingredients": "Aqua, Glycerin, Ceramide NP, Cholesterol"},
    ]).to_csv(tmp_path / "ecom.csv", index=False)
    out, st = convert_ecom(tmp_path / "ecom.csv")
    assert len(out) == 1 and out.iloc[0]["category"] == "Treatments" and out.iloc[0]["price_inr"] == 599
    assert out.iloc[0]["product_name"].startswith("10% Niacinamide")
    pd.DataFrame([{"mrp": 599, "price": 539, "product_name": "Minimalist 10% Niacinamide Face Serum",
                   "rating": 4.3, "brand_name": "Minimalist", "image_url": "https://img/x.jpg"}]).to_csv(
        tmp_path / "nykaa.csv", index=False)
    m, ms = match_nykaa(out, tmp_path / "nykaa.csv")
    assert ms["matched"] == 1 and m.iloc[0]["image_url"].startswith("https://")


def test_nykaa_skin_type_and_key_ingredients():
    from skinsense.import_nykaa import key_ingredients, skin_type_from_text
    assert skin_type_from_text("I have oily skin and it works") == "oily"
    assert skin_type_from_text("my skin is very dry") == "dry"
    assert skin_type_from_text("combo skin here") == "combination"
    assert skin_type_from_text("great for oily skin") is None
    assert skin_type_from_text("great for oily skin", loose=True) == "oily"
    assert skin_type_from_text("nice product") is None
    assert key_ingredients("Minimalist 10% Niacinamide Serum") == ["niacinamide"]
    assert "curcuma longa root extract" in key_ingredients("Ubtan Face Wash with Turmeric")


def test_accounts_hash_sessions_and_profile(tmp_path):
    from skinsense.accounts import AccountError, Accounts
    acc = Accounts(tmp_path / "u.db")
    u = acc.sign_up("Priya Sharma", "Priya@Example.com", "secret123", "secret123")
    with pytest.raises(AccountError):
        acc.sign_up("Priya", "priya@example.com", "another123")          # duplicate email
    with pytest.raises(AccountError):
        acc.sign_up("A", "a@b.co", "short")                              # weak password
    with pytest.raises(AccountError):
        acc.log_in("priya@example.com", "wrong-pass")
    assert acc.log_in(" PRIYA@example.com ", "secret123")["id"] == u["id"]
    import sqlite3
    raw = sqlite3.connect(tmp_path / "u.db").execute("SELECT pw_hash FROM users").fetchone()[0]
    assert b"secret123" not in raw                                        # only the hash is stored
    tok = acc.new_session(u["id"])
    assert acc.user_for_session(tok)["email"] == "priya@example.com"
    acc.save_profile(u["id"], {"routine": ["P1"], "skin_type": "dry"})
    assert acc.load_profile(u["id"])["routine"] == ["P1"]
    acc.end_session(tok)
    assert acc.user_for_session(tok) is None


def test_app_login_gate_and_saved_routine(bundle, monkeypatch, tmp_path):
    """Opening the site shows log in / sign up; an account's routine comes back on the next visit."""
    import runpy
    import joblib
    from streamlit_stub import make_stub
    from skinsense.accounts import Accounts
    _, out = bundle
    path = out / "m" / "demo_bundle.joblib"
    db = tmp_path / "users.db"
    monkeypatch.setenv("SKINSENSE_BUNDLE", str(path))
    monkeypatch.setenv("SKINSENSE_USERS_DB", str(db))
    pids = list(joblib.load(path)["products"].index[:2])

    def run(script, query=None, state=None):
        st = make_stub(script)
        st.query_params = dict(query or {})
        st.session_state.update(state or {})
        monkeypatch.setitem(sys.modules, "streamlit", st)
        try:
            runpy.run_path(str(ROOT / "app" / "app.py"), run_name="__main__")
        except st.StopApp:
            pass
        return st

    st = run({})                                                         # first visit: auth page only
    assert ("button", "Create account", "btn_signup") in st.calls and "user" not in st.session_state
    st = run({"su_name": "Neha", "su_email": "neha@example.com", "su_pw": "password1", "su_pw2": "password1",
              ("button", "btn_signup"): True})
    token = st.query_params["session"]
    assert st.session_state["user"]["name"] == "Neha"
    uid = st.session_state["user"]["id"]
    Accounts(db).save_profile(uid, {"skin_type": "dry", "routine": pids, "feedback": [[pids[0], "worked"]]})
    st = run({}, query={"session": token})                               # refresh / new visit
    s = st.session_state
    assert s["user"]["id"] == uid and s["_p_routine"] == pids and s["skin_type"] == "dry"
    assert s["fb_profile"].feedback == [(pids[0], "worked")]
    st = run({}, query={"session": "forged-token"})                       # invalid token -> auth page
    assert "user" not in st.session_state


def test_sharpness_ignores_photo_resolution():
    """A sharp high-resolution phone photo must not be rejected as blurry; a genuinely blurred one must."""
    import cv2
    from skinsense.skin_image import _sharpness
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur((rng.random((400, 400)) * 255).astype(np.uint8), (3, 3), 0)
    big = cv2.resize(base, (3000, 3000), interpolation=cv2.INTER_CUBIC)      # like a 9 MP phone photo
    assert _sharpness(big) > 35
    assert _sharpness(cv2.GaussianBlur(base, (31, 31), 0)) < 12


@pytest.mark.parametrize("tone", [(235, 190, 165), (160, 110, 80), (85, 55, 42)])
def test_face_concerns_find_spots_on_every_skin_tone(tone):
    """Red bumps and dark spots are found relative to the person's own skin, on light and dark skin."""
    import cv2
    from skinsense.skin_image import concern_analysis
    rng = np.random.default_rng(3)
    clean = np.clip(np.full((600, 600, 3), tone, np.float32) + rng.normal(0, 2.5, (600, 600, 3)), 0, 255).astype(np.uint8)
    assert all(c["rank"] == 0 for c in concern_analysis(clean)["concerns"])
    acne, spots = clean.copy(), clean.copy()
    red = tuple(int(v) for v in np.array(tone) * np.array([1.0, 0.72, 0.72]))
    for i in range(10):
        x, y = (100 + 10 * i if i % 2 else 430 + 8 * i), 320 + 12 * i
        cv2.circle(acne, (x, y), 7, red, -1)
        cv2.circle(spots, (100 + 10 * i, 320 + 12 * i), 6, tuple(int(v) for v in np.array(tone) * 0.78), -1)
    r = concern_analysis(cv2.GaussianBlur(acne, (5, 5), 0))
    assert r["top_concern"] == "Breakouts & acne" and r["n_acne"] >= 6
    assert concern_analysis(cv2.GaussianBlur(spots, (5, 5), 0))["n_dark_spots"] >= 5


def test_fetch_images_matches_brand_and_name(tmp_path, monkeypatch):
    """Photo lookup: same brand + similar name is used, other brands are not; works without network."""
    import io
    from PIL import Image
    from skinsense import fetch_images as FI
    assert FI.best_match("The Ordinary", "Niacinamide 10% + Zinc 1%", [
        {"brands": "Other Brand", "product_name": "Niacinamide 10% + Zinc 1%", "image_front_url": "http://x/1.jpg"},
        {"brands": "The Ordinary", "product_name": "The Ordinary Niacinamide 10% + Zinc 1% 30ml",
         "image_front_url": "http://x/2.jpg", "code": "123"}])["image"] == "http://x/2.jpg"
    assert FI.best_match("CeraVe", "Hydrating Cleanser", [
        {"brands": "CeraVe", "product_name": "Eye Repair Cream", "image_front_url": "http://x/3.jpg"}]) is None
    monkeypatch.setattr(FI, "IMAGE_DIR", tmp_path / "img")
    monkeypatch.setattr(FI, "SOURCES", tmp_path / "src.csv")
    monkeypatch.setattr(FI, "LOG", tmp_path / "log.csv")
    monkeypatch.setattr(FI, "INGREDIENTS", tmp_path / "obf.csv")
    monkeypatch.setattr(FI.C, "LOOKUPS", tmp_path)
    prods = pd.DataFrame({"brand_name": ["The Ordinary", "Nobrand"], "product_name": ["Niacinamide 10% + Zinc 1%", "X"],
                          "ingredients_note": ["key ingredients from product name", None]}, index=["P1", "P2"])
    buf = io.BytesIO(); Image.new("RGB", (50, 50), "white").save(buf, format="PNG")
    fake = {"products": [{"brands": "The Ordinary", "product_name": "Niacinamide 10% + Zinc 1%",
                          "image_front_url": "http://x/2.jpg", "code": "123",
                          "ingredients_text": "Aqua, Niacinamide, Pentylene Glycol, Zinc PCA, Dimethyl Isosorbide"}]}
    res = FI.run(prods, fetch=lambda url: fake, get_bytes=lambda url: buf.getvalue(), wait=0, log=lambda m: None)
    assert res == {"tried": 2, "found": 1, "errors": 0, "ingredient_lists": 1}
    assert "Zinc PCA" in pd.read_csv(tmp_path / "obf.csv")["ingredients"][0]
    assert (tmp_path / "img" / "P1.jpg").exists() and not (tmp_path / "img" / "P2.jpg").exists()
    assert FI.run(prods, fetch=lambda url: fake, wait=0, log=lambda m: None)["tried"] == 0   # resumes, no repeats


def test_import_purplle_detects_columns_brand_and_price(tmp_path):
    """Indian skincare dataset: columns found by content, brand split from the name, price from Nykaa."""
    from skinsense.import_purplle import convert, parse_skin_types, split_brand
    assert split_brand("Dot & Key Vitamin C Serum", ["Dot & Key", "Dot"]) == ("Dot & Key", "Vitamin C Serum")
    assert parse_skin_types("Dry,Oily,Normal") == ["dry", "oily", "normal"]
    rows = [["Oily,Combination", "Minimalist 10% Niacinamide Face Serum", "Acne", "https://www.purplle.com/product/a",
             "https://media6.ppl-media.com//static/img/product/1/a.jpg"],
            ["Dry", "Minimalist Vitamin B5 10% Moisturizer", "Dryness", "https://www.purplle.com/product/b",
             "https://media6.ppl-media.com//static/img/product/2/b.jpg"],
            ["Oily", "Lakme Absolute Matte Lipstick", "", "https://www.purplle.com/product/c", "https://x/c.jpg"]]
    f = tmp_path / "skin.csv"
    pd.DataFrame(rows, columns=["Skin Type", "Product", "Concern", "Product URL", "Image URL"]).to_csv(f, index=False)
    nk = tmp_path / "nk.csv"
    pd.DataFrame([{"brand_name": "Minimalist", "product_id": 1, "image_url": "https://nk/1.jpg", "mrp": 599,
                   "price": 549, "product_title": "Minimalist 10% Niacinamide Face Serum (30ml)", "rating": 4.4}]).to_csv(nk, index=False)
    out, st = convert(f, nk)
    assert st["skincare"] == 2 and st["products_written"] == 1          # lipstick dropped; one price found
    r = out.iloc[0]
    assert r["brand"] == "Minimalist" and r["price_inr"] == 599 and r["made_for"] == "oily, combination"
    assert r["ingredients"] == "niacinamide" and r["image_url"].startswith("https://media6")


@pytest.mark.parametrize("fmt", ["coco", "yolo", "csv"])
def test_concern_dataset_reads_roboflow_exports(tmp_path, fmt):
    """Roboflow 'Face Skin Problems' exports (COCO / YOLO / multi-label CSV) -> image-level concern labels."""
    import json
    from PIL import Image
    from skinsense.concern_model import load_dataset, label_matrix
    names = ["Acne", "Dark-Spots", "Dry-Skin", "Englarged-Pores", "Eyebags", "Oily-Skin", "Skin-Redness", "Wrinkles"]
    labels = {"a.jpg": [0, 6], "b.jpg": [4], "c.jpg": []}
    for split in ("train", "valid", "test"):
        d = tmp_path / split
        img_dir = d / "images" if fmt == "yolo" else d
        img_dir.mkdir(parents=True)
        for f in labels:
            Image.new("RGB", (32, 32)).save(img_dir / f)
        if fmt == "coco":
            js = {"categories": [{"id": i, "name": n} for i, n in enumerate(names)],
                  "images": [{"id": i, "file_name": f} for i, f in enumerate(labels)],
                  "annotations": [{"image_id": i, "category_id": c} for i, f in enumerate(labels) for c in labels[f]]}
            (d / "_annotations.coco.json").write_text(json.dumps(js))
        elif fmt == "yolo":
            (d / "labels").mkdir()
            for f, cs in labels.items():
                (d / "labels" / (f[:-4] + ".txt")).write_text("".join(f"{c} 0.5 0.5 0.1 0.1\n" for c in cs))
        else:
            rows = ["filename," + ",".join(f" {n}" for n in names)]
            rows += [f + "," + ",".join("1" if i in cs else "0" for i in range(len(names))) for f, cs in labels.items()]
            (d / "_classes.csv").write_text("\n".join(rows))
    if fmt == "yolo":
        (tmp_path / "data.yaml").write_text("nc: 8\nnames: [" + ", ".join(f"'{n}'" for n in names) + "]\n")
    splits, keys = load_dataset(tmp_path)
    assert keys == ["acne", "dark_spots", "dry", "eye_bags", "oily", "pores", "redness", "wrinkles"]
    y = label_matrix(sorted(splits["train"], key=lambda t: t[0].name), keys)
    assert y[0].tolist() == [1, 0, 0, 0, 0, 0, 1, 0] and y[1][keys.index("eye_bags")] == 1 and y[2].sum() == 0


def test_concerns_from_model_levels_and_mapping():
    from skinsense.skin_image import concerns_from_model
    r = concerns_from_model({"acne": {"probability": 0.92, "threshold": 0.4},
                             "wrinkles": {"probability": 0.2, "threshold": 0.5},
                             "eye_bags": {"probability": 0.55, "threshold": 0.5}})
    by = {c["key"]: c for c in r["concerns"]}
    assert by["acne"]["level"] == "very likely" and by["wrinkles"]["rank"] == 0 and by["eye_bags"]["level"] == "possible"
    assert r["top_concern"] == "Breakouts & acne" and by["eye_bags"]["product_type"] == "Eye cream"


def test_buy_links_and_photos_from_catalogue(tmp_path, monkeypatch):
    """Where to buy: product page with listed price first, then shop searches. Photos reused from a shop catalogue."""
    import io
    from PIL import Image
    from skinsense import fetch_images as FI
    from skinsense.engine import SkinSenseEngine
    e = SkinSenseEngine(str(ROOT / "models" / "demo_bundle.joblib"), load_extra_catalogues=False)
    pid = e.products.index[0]
    links = e.buy_links(pid)
    assert links[0]["store"] == "Sephora US" and "sephora.com/search" in links[0]["url"]
    assert {l["store"] for l in links} >= {"Nykaa", "Amazon India", "Purplle"}
    e.products["source_url"] = pd.Series({pid: "https://www.nykaa.com/some-product/p/123"}, dtype=object)
    e.products["country"] = pd.Series({pid: "India"}, dtype=object)
    links = e.buy_links(pid)
    assert links[0]["store"] == "Nykaa" and links[0]["price"].startswith("₹") and links[0]["kind"] == "product"
    assert [l["store"] for l in links].count("Nykaa") == 1

    monkeypatch.setattr(FI, "IMAGE_DIR", tmp_path / "img")
    monkeypatch.setattr(FI, "SOURCES", tmp_path / "src.csv")
    monkeypatch.setattr(FI.C, "LOOKUPS", tmp_path)
    prods = pd.DataFrame({"brand_name": ["The Ordinary", "CeraVe"],
                          "product_name": ["Niacinamide 10% + Zinc 1%", "Hydrating Cleanser"]}, index=["P1", "P2"])
    cat = tmp_path / "nykaa.csv"
    pd.DataFrame({"brand_name": ["The Ordinary", "Plum"],
                  "product_title": ["The Ordinary Niacinamide 10% + Zinc 1% (30ml)", "Plum Green Tea Toner"],
                  "image_url": ["https://img/1.jpg", "https://img/2.jpg"]}).to_csv(cat, index=False)
    buf = io.BytesIO(); Image.new("RGB", (40, 40), "white").save(buf, format="PNG")
    r = FI.from_catalogue(prods, cat, get_bytes=lambda u: buf.getvalue(), log=lambda m: None)
    assert r["found"] == 1 and (tmp_path / "img" / "P1.jpg").exists()


def test_reviews_and_active_dupes(bundle):
    """Real reviews under a product; cheaper Indian options found from key actives when lists are partial."""
    from skinsense.engine import SkinSenseEngine
    _, out = bundle
    e = SkinSenseEngine(str(out / "m" / "demo_bundle.joblib"), load_extra_catalogues=False)
    pid = e.corpus["product_id"].value_counts().index[0]
    rv = e.product_reviews(pid, "oily", k=3)
    assert 1 <= len(rv) <= 3 and all(len(r["text"]) <= 300 for r in rv) and e.review_count(pid) >= len(rv)
    p = e.products
    a, b = p.index[:2]
    cat = p.loc[a, "secondary_category"]
    e.products = p.assign(country=None)
    e.products.loc[[a, b], "secondary_category"] = cat
    e.products.loc[b, "country"] = "India"
    e.products.at[a, "product_name"] = "Brightening 10% Niacinamide Serum"
    e.products.at[b, "product_name"] = "Niacinamide Face Serum"
    e.products.loc[a, "price_inr"], e.products.loc[b, "price_inr"] = 3000, 500
    d = e.active_dupes(a, "oily")
    assert d and d[0]["product_id"] == b and "niacinamide" in d[0]["shared_actives"] and d[0]["saves_inr"] == 2500


def test_brand_origins_and_quiz_with_photo():
    from skinsense.brands import origin_of
    from skinsense import plain as P
    assert origin_of("COSRX") == "Korea" and origin_of("Beauty of Joseon") == "Korea"
    assert origin_of("Minimalist") == "India" and origin_of("Dot & Key", True) == "India"
    assert origin_of("Cetaphil", True) == "International" and origin_of("Cetaphil") is None
    votes = P.quiz_votes(["normal", "normal", "dry", "normal", "normal", "dry", "normal"])
    final, note = P.combine_with_photo(votes, "oily", 0.9)
    assert final == "normal" and "flash" in note                     # lighting cannot overrule clear answers
    final, _ = P.combine_with_photo(P.quiz_votes(["combination", "oily", "combination", "oily"]), "oily", 0.9)
    assert final == "oily"                                         # a split vote can be tipped by the photo
    adv = P.context_advice("25-34", "Female", "Mostly jawline / chin", "Yes, usually")
    assert adv["suggest_concern"] == "Breakouts & acne" and "hormonal" in adv["notes"][0]
    assert "retinoid" in P.context_advice("Under 18", "Male", "I rarely break out", "Not applicable")["avoid_groups"]


def test_import_catalogue_nykaa_and_open_beauty_facts(tmp_path):
    """Nykaa catalogue (Korean + international brands, no duplicates of trained products) and offline OBF matching."""
    import gzip
    from skinsense.import_catalogue import enrich, nykaa_catalogue, obf_index, read_obf
    base = {"in_stock": True, "rating": 4.4, "rating_count": 10, "tags": "", "listing_url": "", "listing_page_no": 1}
    pd.DataFrame([
        {**base, "brand_name": "COSRX", "product_id": 11, "image_url": "https://nk/11.jpg", "mrp": 1250, "price": 999,
         "product_title": "COSRX Advanced Snail 96 Mucin Power Essence", "product_url": "https://www.nykaa.com/p/11",
         "listing_page_name": "face-serums"},
        {**base, "brand_name": "Minimalist", "product_id": 12, "image_url": "https://nk/12.jpg", "mrp": 599, "price": 549,
         "product_title": "Minimalist 10% Niacinamide Face Serum", "product_url": "u", "listing_page_name": "serums"},
        {**base, "brand_name": "Lakme", "product_id": 14, "image_url": "https://nk/14.jpg", "mrp": 500, "price": 450,
         "product_title": "Lakme Matte Lipstick", "product_url": "u", "listing_page_name": "lipstick"},
    ]).to_csv(tmp_path / "nk.csv", index=False)
    cat, st = nykaa_catalogue(tmp_path / "nk.csv", trained_ids={"NK12"})
    assert st["skincare"] == 2 and st["already_in_model"] == 1 and list(cat["product_id"]) == ["IN-NY-11"]
    assert cat.iloc[0]["country"] == "Korea" and cat.iloc[0]["price_inr"] == 1250
    with gzip.open(tmp_path / "obf.csv.gz", "wt") as f:
        pd.DataFrame([{"code": "1", "product_name": "Advanced Snail 96 Mucin Power Essence", "brands": "COSRX",
                       "ingredients_text": "Snail Secretion Filtrate, Betaine, Butylene Glycol, Sodium Polyacrylate",
                       "image_front_url": "https://obf/1.jpg"}]).to_csv(f, sep="\t", index=False)
    idx = obf_index(read_obf(tmp_path / "obf.csv.gz"))
    prods = pd.DataFrame({"brand_name": ["COSRX"], "product_name": ["Advanced Snail 96 Mucin Power Essence"]},
                         index=["IN-NY-11"])
    ing, img = enrich(prods, idx, {"IN-NY-11"}, {"IN-NY-11"})
    assert "Snail Secretion Filtrate" in ing[0]["ingredients"] and img[0]["image_url"] == "https://obf/1.jpg"


def test_shop_export_and_sephora_photo_join(tmp_path, monkeypatch):
    """A shop export (e.g. Tira) adds new products and extra priced links; a Sephora export joins photos by productId."""
    from skinsense import fetch_images as FI
    from skinsense.import_catalogue import shop_catalogue
    existing = pd.DataFrame({"brand_name": ["COSRX"], "product_name": ["Advanced Snail 96 Mucin Power Essence"]},
                            index=["IN-NY-11"])
    f = tmp_path / "tira.csv"
    pd.DataFrame({"brandName": ["COSRX", "Dr.Althea"],
                  "productName": ["COSRX Advanced Snail 96 Mucin Power Essence 100ml", "Dr.Althea 345 Relief Cream"],
                  "price": ["₹1,150", "₹1,800"], "imageUrl": ["https://t/1.jpg", "https://t/2.jpg"],
                  "productUrl": ["https://www.tirabeauty.com/product/1", "https://www.tirabeauty.com/product/2"]}).to_csv(f, index=False)
    new, links, st = shop_catalogue(f, "Tira", existing)
    assert st["extra_links"] == 1 and links.iloc[0]["product_id"] == "IN-NY-11" and links.iloc[0]["price_inr"] == 1150
    assert list(new["product_id"]) == ["IN-TI-dr-althea-345-relief-cream"] and new.iloc[0]["country"] == "Korea"

    monkeypatch.setattr(FI, "IMAGE_DIR", tmp_path / "img")
    monkeypatch.setattr(FI.C, "LOOKUPS", tmp_path)
    prods = pd.DataFrame({"brand_name": ["A"] * 6, "product_name": list("abcdef")}, index=[f"P{i}" for i in range(6)])
    sep = tmp_path / "sephora.csv"
    pd.DataFrame({"productId": [f"P{i}" for i in range(6)], "displayName": list("abcdef"),
                  "heroImage": [f"https://s/{i}.jpg" for i in range(6)]}).to_csv(sep, index=False)
    r = FI.from_catalogue(prods, sep, log=lambda m: None)
    assert r["found"] == 6 and len(pd.read_csv(tmp_path / "product_images.csv")) == 6


def test_chat_answers_skin_concerns_and_actives_in_plain_words(bundle):
    from skinsense.chat import Advisor
    from skinsense.engine import SkinSenseEngine
    _, out = bundle
    a = Advisor(SkinSenseEngine(out / "m" / "demo_bundle.joblib", load_extra_catalogues=False))
    r = a.ask("i have been getting small pimples on my forehead, they arent like normal pimples, just bumps")
    assert r["mode"] == "offline" and "clogged pores" in r["answer"] and "dermatologist" in r["answer"]
    assert a.ask("whitehead")["mode"] == "offline" and a.ask("small bumps on forehead")["mode"] == "offline"
    r = a.ask("can i use retinol, im 20")
    assert r["answer"].startswith("**Yes**, at 20") and "sunscreen" in r["answer"]
    assert "skip over-the-counter retinol" in a.ask("can I use retinol? I'm 15")["answer"]
    assert "Marks left" not in a.ask("acne marks")["answer"] and "fade" in a.ask("acne marks")["answer"]
    assert a.ask("hello")["answer"].startswith("Hi!")
    assert "Here's what reviewers say" not in a.ask("dark circles")["answer"]


def test_admin_portal_accounts(tmp_path, monkeypatch):
    """The admin account is created from its secret, demo users are seeded once, admins can't be deleted."""
    from skinsense.accounts import AccountError, Accounts, is_admin
    monkeypatch.setenv("SKINSENSE_ADMIN_PASSWORD", "adminpass123")
    acc = Accounts(tmp_path / "u.db")
    acc.ensure_admin()
    acc.ensure_admin()                                                   # idempotent
    admin = acc.log_in("koenadargan897@gmail.com", "adminpass123")
    assert is_admin(admin) and not is_admin({"email": "someone@example.com"}) and not is_admin(None)
    assert acc.seed_demo_users([f"P{i}" for i in range(40)], n=21) == 21
    assert acc.seed_demo_users(["P1"], n=21) == 0                        # not seeded twice
    users = acc.list_users()
    assert len(users) == 22 and sum(u["is_demo"] for u in users) == 21
    demo = next(u for u in users if u["is_demo"])
    with pytest.raises(AccountError):
        acc.log_in(demo["email"], "")                                     # demo accounts can't be logged into
    with pytest.raises(AccountError):
        acc.delete_user(admin["id"])
    acc.delete_user(demo["id"])
    assert acc.delete_demo_users() == 20 and len(acc.list_users()) == 1
