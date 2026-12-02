"""SkinSense v3 - Explainable, Personalized Skincare Intelligence (Streamlit).

    python run.py demo      # simulated data, works out of the box
    python run.py app       # real bundle if trained, else the demo bundle
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skinsense import config as C                     # noqa: E402
from skinsense import skin_image as SI                 # noqa: E402
from skinsense.accounts import DB_PATH as ACCOUNTS_DB, AccountError, Accounts, is_admin  # noqa: E402
from skinsense.chat import Advisor                     # noqa: E402
from skinsense.engine import SkinSenseEngine, default_bundle  # noqa: E402
from skinsense.feedback import FEEDBACK_LABELS         # noqa: E402
from skinsense import plain as P                       # noqa: E402

sys.path.insert(0, str(ROOT / "app"))
import theme as T                                      # noqa: E402

st.set_page_config(page_title="SkinSense", layout="wide")


def html(block: str):
    # no blank lines / indentation, so Streamlit's markdown keeps it as one raw HTML block
    st.markdown("\n".join(line.strip() for line in block.splitlines() if line.strip()), unsafe_allow_html=True)


html(T.CSS)


# ------------------------------------------------------------------ loading
bundle_path = default_bundle()
if not bundle_path.exists():
    html(T.nav(True))
    html(T.hero("your", 0))
    st.info("No trained model found. Build the **simulated demo** (realistic fictional catalogue, "
            "~1 min), or train on Kaggle data with `python run.py train --data-dir data/raw`.")
    if st.button("Build demo now", type="primary"):
        from skinsense.demo import build_demo
        with st.spinner("Simulating data and training all models..."):
            build_demo()
        st.rerun()
    st.stop()


@st.cache_resource(show_spinner="Loading models...")
def get_engine(path: str, mtime: float, extra_stamp: tuple = ()):
    eng = SkinSenseEngine(path)
    eng.warm_up()                  # review search index for the chat, built in the background
    return eng


def _extra_stamp() -> tuple:
    """Reload the engine when files in data/extra change."""
    d = ROOT / "data" / "extra"
    return tuple(sorted((f.name, f.stat().st_mtime) for f in d.glob("*.csv"))) if d.exists() else ()


@st.cache_resource
@st.cache_resource
def get_concern_model():
    """Trained face-concern model (python run.py train-concerns); None until it exists."""
    from skinsense.concern_model import MODEL_PATH, ConcernClassifier
    if not MODEL_PATH.exists():
        return None
    try:
        return ConcernClassifier(MODEL_PATH)
    except Exception:
        return None


def get_classifier():
    path = C.MODELS / "vit_skin.pt"
    if not path.exists():
        return None
    try:
        return SI.SkinTypeClassifier(str(path))
    except Exception:
        return None


try:
    E = get_engine(str(bundle_path), bundle_path.stat().st_mtime, _extra_stamp())
except Exception as load_error:          # e.g. bundle saved with different library versions
    st.warning(f"Saved models couldn't be loaded ({type(load_error).__name__}); retraining the demo...")
    from skinsense.demo import build_demo
    with st.spinner("Simulating data and training all models (about a minute)..."):
        build_demo(force=True)
    get_engine.clear()
    st.rerun()
ss = st.session_state
ss.setdefault("skin_type", "oily"); ss.setdefault("sensitive", False); ss.setdefault("budget", 4000)
ss.setdefault("chat", [])
if "advisor" not in ss or ss.get("advisor_bundle") != str(bundle_path):
    ss.advisor = Advisor(E); ss.advisor_bundle = str(bundle_path)
    ss.fb_profile = E.new_profile()
ss.setdefault("fb_profile", E.new_profile())

if E.extra_info.get("error"):
    st.warning(f"Couldn't load the extra product list in data/extra: {E.extra_info['error']}")
labels = dict(E._names.items())
options = sorted(labels, key=lambda p: labels[p])
# real data: Simple mode shows only products with a real photo (the simulated demo has fictional products, no photos)
photo_options = [] if E.is_demo else [p_ for p_ in options if E.has_photo(p_)]
n_with_photo = len(photo_options)
categories = sorted(E.products["secondary_category"].unique())


# ------------------------------------------------------------------ accounts (sign up / log in)
# Each user's skin type, budget, routine and ratings are saved to their account (data/users.db), so
# they come back after a refresh or on another visit. A refresh keeps the user signed in through a
# session token in the address (?session=...); "Log out" ends it.
@st.cache_resource
def get_accounts():
    import os
    return Accounts(os.environ.get("SKINSENSE_USERS_DB", str(ACCOUNTS_DB)))


ACC = get_accounts()


@st.cache_resource
def _prepare_accounts(_acc):
    """Once per server start: create the admin from its secret, and add the sample (demo) users."""
    import os
    _acc.ensure_admin()
    if os.environ.get("SKINSENSE_DEMO_USERS", "1") != "0":
        _acc.seed_demo_users(photo_options or options, n=21)
    return True


_prepare_accounts(ACC)


def _snapshot() -> dict:
    return {"skin_type": ss.skin_type, "sensitive": bool(ss.sensitive), "budget": int(ss.budget),
            "routine": list(ss.get("_p_routine", ss.get("routine", []))),
            "feedback": [list(f) for f in ss.fb_profile.feedback]}


def _apply(profile: dict):
    if profile.get("skin_type") in C.SKIN_TYPES:
        ss.skin_type = profile["skin_type"]
    ss.sensitive = bool(profile.get("sensitive", ss.sensitive))
    ss.budget = int(profile.get("budget", ss.budget))
    routine = [p for p in profile.get("routine", []) if p in labels]
    ss["routine"] = ss["_p_routine"] = routine
    ss.fb_profile.reset()
    for item in profile.get("feedback", []):
        if len(item) == 2 and item[0] in labels and item[1] in FEEDBACK_LABELS:
            ss.fb_profile.add(item[0], item[1])


def _signed_in(user: dict, token: str):
    ss.user, ss.session_token = user, token
    try:
        st.query_params["session"] = token
    except Exception:
        pass
    _apply(ACC.load_profile(user["id"]))
    ss._saved = _snapshot()


def do_login():
    try:
        u = ACC.log_in(ss.get("li_email", ""), ss.get("li_pw", ""))
        _signed_in(u, ACC.new_session(u["id"]))
        ss._toast = f"Welcome back, {u['name'].split()[0]}"
    except AccountError as ex:
        ss._auth_error = str(ex)
    ss.li_pw = ""


def do_signup():
    try:
        u = ACC.sign_up(ss.get("su_name", ""), ss.get("su_email", ""), ss.get("su_pw", ""), ss.get("su_pw2", ""))
        _signed_in(u, ACC.new_session(u["id"]))
        ss._toast = f"Account created. Welcome, {u['name'].split()[0]}"
    except AccountError as ex:
        ss._auth_error = str(ex)
    ss.su_pw = ss.su_pw2 = ""


def do_guest():
    ss.guest = True


def do_logout():
    _save_account()
    ACC.end_session(ss.get("session_token"))
    try:
        st.query_params.pop("session", None)
    except Exception:
        pass
    keep_keys = set()
    for k in list(ss.keys()):
        if k not in keep_keys:
            del ss[k]


def _save_account():
    if ss.get("user"):
        snap = _snapshot()
        if snap != ss.get("_saved"):
            ACC.save_profile(ss.user["id"], snap)
            ss._saved = snap


def auth_page():
    html(T.nav(E.is_demo))
    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        html('<div class="ss-auth"><div class="ss-logo">skin<i>sense</i></div>'
             '<h2>Skincare picks that fit your skin</h2>'
             '<p>Sign in to keep your skin profile, routine and ratings every time you visit.</p></div>')
        if ss.get("_auth_error"):
            st.error(ss.pop("_auth_error"))
        t_in, t_up = st.tabs(["Log in", "Create account"])
        with t_in:
            st.text_input("Email", key="li_email", placeholder="you@example.com")
            st.text_input("Password", type="password", key="li_pw")
            st.button("Log in", type="primary", key="btn_login", on_click=do_login)
        with t_up:
            st.text_input("Your name", key="su_name")
            st.text_input("Email", key="su_email", placeholder="you@example.com")
            st.text_input("Password (at least 8 characters)", type="password", key="su_pw")
            st.text_input("Confirm password", type="password", key="su_pw2")
            st.button("Create account", type="primary", key="btn_signup", on_click=do_signup)
        st.divider()
        st.button("Continue without an account", key="btn_guest", on_click=do_guest,
                  help="Try SkinSense without signing up. Your routine and ratings are not saved.")
        st.caption("Your password is stored only as a salted hash. SkinSense does not share your data.")


if not ss.get("user") and not ss.get("guest"):
    try:
        _tok = st.query_params.get("session")
    except Exception:
        _tok = None
    _u = ACC.user_for_session(_tok)
    if _u:
        _signed_in(_u, _tok)
    else:
        auth_page()
        st.stop()
_save_account()


def pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.0%}"


def nice(g: str) -> str:
    return g.replace("_", " ")


def _open_admin():
    ss.page_s = "Admin"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    html('<div class="ss-logo">skin<i>sense</i></div>')
    st.caption("Explainable, personalized skincare intelligence")
    if ss.get("user"):
        a1, a2 = st.columns([1.6, 1])
        a1.markdown(f"**{ss.user['name']}**  \n{ss.user['email']}")
        a2.button("Log out", key="btn_logout", on_click=do_logout)
    else:
        a1, a2 = st.columns([1.6, 1])
        a1.markdown("**Guest**  \nNothing is saved")
        a2.button("Sign in", key="btn_signin", on_click=do_logout)
    if E.is_demo:
        st.warning("**DEMO MODE**: simulated catalogue with fictional brands. "
                   "Train on Kaggle data for real results.")
    if is_admin(ss.get("user")):
        st.button("Open admin portal", type="primary", key="btn_admin", on_click=_open_admin,
                  use_container_width=True)
    st.markdown(f"**Your profile**  \nSkin type: {ss.skin_type.title()}" + (" · sensitive" if ss.sensitive else "")
                + f"  \nBudget: up to ₹{int(ss.budget):,} per product")
    st.caption("Change these on the Get started page.")
    n_fb = len(ss.fb_profile.feedback)
    st.caption(f"Personalisation: {n_fb} rating(s)")
    ss.advisor.profile.update({"skin_type": ss.skin_type, "sensitive": ss.sensitive, "budget_inr": ss.budget,
                               "feedback_profile": ss.fb_profile})
    st.divider()
    if (C.LOOKUPS / "image_sources.csv").exists():
        st.caption("Some product photos: Open Beauty Facts (openbeautyfacts.org), CC BY-SA.")
    st.caption("SkinSense predicts consumer preference patterns from reviews. It does not diagnose skin "
               "or guarantee safety. Consult a dermatologist for skin conditions.")

html(T.marquee(["explainable skincare intelligence", "preference match from real reviews",
                  "confidence on every answer", "routine optimiser", "cosmetovigilance signals",
                  "not medical advice"]))
html(T.nav(E.is_demo))

SIMPLE_PAGES = ["Get started", "Skin scan", "Check a product", "My routine", "Ask SkinSense"]
START, SCHECK, SROUTINE = SIMPLE_PAGES[0], SIMPLE_PAGES[2], SIMPLE_PAGES[3]
ss.setdefault("page_s", START)
SCAN, ASK = SIMPLE_PAGES[1], SIMPLE_PAGES[4]

# Streamlit drops a widget's value when a page that doesn't show it runs. Keep a shadow copy
# ("_p_<key>") of cross-page selections and restore it before the widget is drawn again.
PERSIST = {"check": options[0], "dupe": options[0], "compare_sel": options[:2], "owned": [],
           "routine": [], "fb_pid": options[0]}
for _k, _default in PERSIST.items():
    if _k not in ss:
        ss[_k] = ss.get(f"_p_{_k}", _default)




def setp(key: str, value):
    ss[key] = value
    ss[f"_p_{key}"] = value


def getp(key: str):
    return ss.get(key, ss.get(f"_p_{key}", PERSIST.get(key)))


def keep(key: str, value):
    ss[f"_p_{key}"] = value
    return value

# ------------------------------------------------------------------ actions (run as callbacks, before rerun)


def go_s(page_name: str, **state):
    """Simple-mode navigation callback."""
    def _cb():
        for k, v in state.items():
            setp(k, v) if k in PERSIST else ss.__setitem__(k, v)
        ss.page_s = page_name
    return _cb


def add_to_routine(pid: str):
    def _cb():
        cur = list(getp("routine"))
        if pid not in cur:
            setp("routine", cur + [pid])
        ss._toast = f"Added {labels[pid]} to your routine"
    return _cb


def rate(pid: str, kind: str):
    def _cb():
        ss.fb_profile.add(pid, kind)
        ss._toast = f"Saved: {FEEDBACK_LABELS[kind]}"
    return _cb


def use_routine(pids: list[str]):
    def _cb():
        setp("routine", list(pids))
        ss._toast = "Saved as your current routine"
    return _cb


def use_concern(concern: str | None, ptype: str | None = None, go_start: bool = True):
    def _cb():
        if concern:
            ss["s_concern"] = concern
        if ptype:
            ss["s_ptype"] = ptype
        if go_start:
            ss.page_s = START
        ss._toast = f"Showing picks for {(concern or ptype).lower()}"
    return _cb


def show_concerns(res: dict, key: str, compact: bool = False):
    """'What we noticed' card for a face photo: visible concerns with a level, marked photo, next step."""
    c = res.get("concerns") or {}
    items = [x for x in c.get("concerns", []) if x["rank"] > 0]
    rows = "".join(
        f'<div class="ss-concern"><span class="name">{x["label"]}</span>'
        f'<span class="lvl lvl-r{x["rank"]}">{x["level"]}</span><span class="why">{x["detail"]}</span></div>'
        for x in items) or '<div class="ss-concern"><span class="name">No clear concerns visible in this photo</span></div>'
    how = ("Checked by the trained skin-concern model" if c.get("method") == "trained model"
           else "Estimated from image measurements")
    html(f'<div class="ss-concerns"><div class="ttl">What we noticed</div>{rows}'
         f'<div class="how">{how}</div></div>')
    if c.get("overlay") is not None and (c.get("n_acne") or c.get("n_dark_spots")) and not compact:
        st.image(c["overlay"], width=260, caption="Red circles: red bumps. Purple circles: dark spots.")
    top = next((x for x in items if x["concern"]), None)
    eye = next((x for x in items if x["product_type"]), None)
    b1, b2 = st.columns(2)
    if top:
        b1.button(f"Find products for {top['label'].lower()}", type="primary", key=f"{key}_top",
                  on_click=use_concern(top["concern"], None, go_start=not compact))
    if eye:
        b2.button("Find an eye cream", key=f"{key}_eye", on_click=use_concern(None, eye["product_type"], go_start=not compact))
    st.caption("A screening of what is visible in this photo, not a medical diagnosis. Lighting, makeup and "
               "filters affect it. For painful, spreading or persistent acne, see a dermatologist.")


def set_skin(st_: str):
    def _cb():
        ss.skin_type = st_
        ss["s_skin"], ss["s_know"] = st_, "Yes"      # so Get started shows (and keeps) the scanned type
        ss._toast = f"Skin type set to {st_}"
    return _cb


if ss.get("_toast"):
    st.toast(ss.pop("_toast"))

def _keep_page():
    # clicking the active pill would deselect it; stay on the last page instead
    if ss.get("page_s") is None:
        ss.page_s = ss.get("_last_page_s", START)


ADMIN = "Admin"
nav_key, nav_pages = "page_s", list(SIMPLE_PAGES)
if is_admin(ss.get("user")):
    nav_pages = nav_pages + [ADMIN]
if hasattr(st, "pills"):          # Streamlit >= 1.40: real pill buttons
    page = st.pills("Navigate", nav_pages, key=nav_key, on_change=_keep_page, label_visibility="collapsed")
else:
    page = st.radio("Navigate", nav_pages, key=nav_key, horizontal=True, label_visibility="collapsed")
page = page or ss.get("_last_page_s", START)
ss._last_page_s = page


# ================================================================== ADMIN PORTAL
def _when(t):
    return pd.to_datetime(t, unit="s").strftime("%d %b %Y") if t else "never"


def _adm_delete(uid: int):
    if not is_admin(ss.get("user")):
        return
    try:
        ACC.delete_user(uid)
        ss._toast = "Account deleted"
    except AccountError as ex:
        ss._toast = str(ex)
    ss.adm_sure = False


def _adm_demo(add: bool):
    if not is_admin(ss.get("user")):
        return
    if add:
        ss._toast = f"Added {ACC.seed_demo_users(photo_options or options, n=21)} demo users"
    else:
        ss._toast = f"Removed {ACC.delete_demo_users()} demo users"


def admin_page():
    import time as _t
    html(T.section("Admin", "portal", eyebrow="for SkinSense admins",
                   sub="Everyone who has an account, what they saved, and how SkinSense is being used."))
    users = ACC.list_users()
    if not users:
        st.info("No accounts yet.")
        return
    rows = []
    for u in users:
        pr = u["profile"]
        fb = pr.get("feedback", [])
        rows.append({"id": u["id"], "Name": u["name"], "Email": u["email"],
                     "Type": "Admin" if u["is_admin"] else ("Demo" if u["is_demo"] else "Real"),
                     "Skin type": (pr.get("skin_type") or "-").title(),
                     "Sensitive": "Yes" if pr.get("sensitive") else "No",
                     "Budget (₹)": int(pr.get("budget") or 0),
                     "Routine products": len(pr.get("routine", [])), "Ratings": len(fb),
                     "Joined": pd.to_datetime(u["created"], unit="s"),
                     "Last login": pd.to_datetime(u["last_login"], unit="s") if u["last_login"] else pd.NaT})
    df = pd.DataFrame(rows)
    now = _t.time()
    week = sum(1 for u in users if u["last_login"] and now - u["last_login"] < 7 * 86400)

    k = st.columns(5)
    k[0].metric("Accounts", len(df))
    k[1].metric("Real users", int((df["Type"] != "Demo").sum()))
    k[2].metric("Demo users", int((df["Type"] == "Demo").sum()))
    k[3].metric("Active in last 7 days", week)
    k[4].metric("Ratings given", int(df["Ratings"].sum()))

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Users by skin type**")
        st.bar_chart(df["Skin type"].value_counts().rename("Users"), color="#3A0F1F")
    with c2:
        st.markdown("**Sign-ups per week**")
        st.bar_chart(df.set_index("Joined").resample("W")["id"].count().rename("Sign-ups"), color="#F4876B")

    routine_counts, liked, disliked = {}, {}, {}
    for u in users:
        for pid in u["profile"].get("routine", []):
            routine_counts[pid] = routine_counts.get(pid, 0) + 1
        for item in u["profile"].get("feedback", []):
            if len(item) == 2:
                bucket = liked if item[1] == "worked" else disliked if item[1] in ("didnt_meet", "discomfort") else None
                if bucket is not None:
                    bucket[item[0]] = bucket.get(item[0], 0) + 1

    def top(d, col):
        t = sorted(d.items(), key=lambda x: -x[1])[:8]
        return pd.DataFrame([{"Product": labels.get(p, p), col: n} for p, n in t])

    c3, c4, c5 = st.columns(3)
    for col, d, title, name in [(c3, routine_counts, "Most saved in routines", "Users"),
                                (c4, liked, "Most liked", "Liked"), (c5, disliked, "Most often not for them", "Ratings")]:
        with col:
            st.markdown(f"**{title}**")
            if d:
                st.dataframe(top(d, name), hide_index=True, use_container_width=True)
            else:
                st.caption("No data yet.")

    st.markdown("### All users")
    f1, f2 = st.columns([2, 1])
    q = f1.text_input("Search by name or email", key="adm_q")
    kind = f2.selectbox("Show", ["Everyone", "Real", "Demo", "Admin"], key="adm_kind")
    view = df
    if q:
        view = view[view["Name"].str.contains(q, case=False) | view["Email"].str.contains(q, case=False)]
    if kind != "Everyone":
        view = view[view["Type"] == kind]
    st.dataframe(view.drop(columns=["id"]), hide_index=True, use_container_width=True,
                 column_config={"Joined": st.column_config.DateColumn(format="DD MMM YYYY"),
                                "Last login": st.column_config.DateColumn(format="DD MMM YYYY")})
    st.download_button("Download as CSV", view.drop(columns=["id"]).to_csv(index=False).encode(),
                       file_name="skinsense_users.csv", mime="text/csv")

    st.markdown("### Manage")
    m1, m2 = st.columns(2)
    with m1:
        deletable = df[df["Type"] != "Admin"]
        if len(deletable):
            pick = st.selectbox("Delete an account", deletable["id"], key="adm_del",
                                format_func=lambda i: f"{df.loc[df.id == i, 'Name'].iat[0]} ({df.loc[df.id == i, 'Email'].iat[0]})")
            sure = st.checkbox("I understand this permanently deletes the account", key="adm_sure")
            st.button("Delete account", disabled=not sure, key="adm_del_btn", on_click=_adm_delete, args=(int(pick),))
    with m2:
        n_demo = int((df["Type"] == "Demo").sum())
        if n_demo:
            st.caption(f"{n_demo} sample accounts are shown so the portal has data. They can't be logged into.")
            st.button("Remove all demo users", key="adm_rm_demo", on_click=_adm_demo, args=(False,))
        else:
            st.button("Add 21 demo users", key="adm_add_demo", on_click=_adm_demo, args=(True,))
    st.caption("Passwords are never visible here: only salted hashes are stored.")


if page == ADMIN:
    if is_admin(ss.get("user")):
        admin_page()
    st.stop()


# ================================================================== SIMPLE MODE PAGES
BUDGETS = [500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000]


def _brand(pid):
    o = E.origin(pid)
    return E.products.loc[pid, "brand_name"] + (f" · {o}" if o else "")


def _name(pid):
    return E.products.loc[pid, "product_name"] if "product_name" in E.products else labels[pid]


def _cat(pid):
    return E.products.loc[pid, "secondary_category"]


def more_picks():
    ss.n_picks = ss.get("n_picks", 3) + 3


if page == START:
    html(T.hero(ss.skin_type + (" sensitive" if ss.sensitive else ""), len(E.products)))
    html(T.step(1, "Tell us about your skin"))
    c1, c2 = st.columns(2)
    with c1:
        know = st.radio("Do you know your skin type?",
                        ["Yes", "Not sure, help me find out", "Upload a photo of my face"], horizontal=True,
                        key="s_know")
        if know == "Yes":
            ss.skin_type = st.selectbox("My skin type is", C.SKIN_TYPES, index=C.SKIN_TYPES.index(ss.skin_type),
                                        format_func=str.title, key="s_skin")
        elif know == "Upload a photo of my face":
            st.caption("Use a front-facing photo in natural light, without filters or makeup. "
                       "The photo is analysed in memory and never stored.")
            up = st.file_uploader("Photo of your face", type=["jpg", "jpeg", "png", "webp"], key="s_face")
            if up is not None:
                from PIL import Image
                rgb = np.array(Image.open(up).convert("RGB"))
                res = SI.analyze(rgb, get_classifier(), get_concern_model())
                pc, rc = st.columns([1, 1.4])
                pc.image(rgb, width=150)
                with rc:
                    if not res["quality"]["ok"]:
                        for msg in res["quality"]["issues"]:
                            st.warning(msg)
                        st.caption("Try another photo, or answer the quick questions instead.")
                    else:
                        if "prediction" in res:
                            guess, how = res["prediction"]["skin_type"], f"{res['prediction']['confidence']:.0%} confidence"
                        else:
                            guess, how = res["heuristic"]["skin_type"], "estimated from shine and texture"
                        guess = guess if guess in C.SKIN_TYPES else "normal"
                        ss.skin_type = guess
                        st.success(f"Your photo suggests **{guess}** skin ({how}).")
                        st.caption("This is a suggestion, not a diagnosis. Pick 'Yes' above to change it.")
                        for note in res["quality"].get("notes", []):
                            st.caption(note)
                if res["quality"]["ok"]:
                    show_concerns(res, "gs_face", compact=True)
        else:
            answers = []
            for i, (q, opts) in enumerate(P.QUIZ):
                a = st.radio(q, list(opts), key=f"s_quiz{i}")
                answers.append(opts[a])
            votes = P.quiz_votes(answers)
            photo_type, photo_conf = None, 0.0
            with st.expander("Double-check with a face photo (optional)"):
                st.caption("Your answers count most. A photo adds a little evidence, because lighting can make skin "
                           "look oilier than it is. The photo is analysed in memory and never stored.")
                upq = st.file_uploader("Photo of your face", type=["jpg", "jpeg", "png", "webp"], key="s_quiz_face")
                if upq is not None:
                    from PIL import Image
                    rq = SI.analyze(np.array(Image.open(upq).convert("RGB")), get_classifier(), get_concern_model())
                    if rq["quality"]["ok"]:
                        if "prediction" in rq:
                            photo_type, photo_conf = rq["prediction"]["skin_type"], rq["prediction"]["confidence"]
                        else:
                            photo_type, photo_conf = rq["heuristic"]["skin_type"], 0.5
                        photo_type = photo_type if photo_type in C.SKIN_TYPES else None
                    else:
                        for msg in rq["quality"]["issues"]:
                            st.warning(msg)
            ss.skin_type, note = P.combine_with_photo(votes, photo_type, photo_conf)
            st.success(f"Looks like you have **{ss.skin_type}** skin.")
            if note:
                st.caption(note)
    with c2:
        sens = st.radio(P.SENSITIVE_Q[0], P.SENSITIVE_Q[1], horizontal=True, key="s_sens",
                        index=0 if ss.sensitive else 2)
        ss.sensitive = sens == "Yes, often"
        ss.budget = st.select_slider("My budget per product", BUDGETS, value=min(BUDGETS, key=lambda b: abs(b - ss.budget)),
                                     format_func=lambda b: f"₹{b:,}", key="s_budget")
        with st.expander("A bit more about you (optional, improves advice)"):
            st.caption("Used only to tailor advice, for example spotting breakouts that may be hormonal.")
            a1, a2 = st.columns(2)
            age = a1.selectbox("Age", P.AGE_GROUPS, key="s_age")
            sex = a2.selectbox("Sex", P.SEXES, key="s_sex")
            area = st.selectbox("Where do you usually break out?", P.BREAKOUT_AREAS, key="s_area")
            cycle = st.radio(P.CYCLE_Q[0], P.CYCLE_Q[1], horizontal=True, key="s_cycle") if sex == "Female" else "Not applicable"
        ctx = P.context_advice(age, sex, area, cycle, ss.get("s_concern"))
    html(T.step(2, "What would you like help with?"))
    concern = st.radio("My main concern", list(P.CONCERNS), horizontal=True, key="s_concern")
    for note in ctx["notes"]:
        st.info(note)
    if ctx["suggest_concern"] and ctx["suggest_concern"] != concern:
        st.button(f"Switch to '{ctx['suggest_concern']}'", key="s_ctx_concern",
                  on_click=use_concern(ctx["suggest_concern"], None, go_start=False))
    ptype = st.radio("I'm looking for", list(P.PRODUCT_TYPES), horizontal=True, key="s_ptype")
    from skinsense.brands import ORIGIN_LABELS
    pool = photo_options if (not E.is_demo) else options
    counts = E.products.loc[pool, "country"].value_counts().to_dict() if "country" in E.products else {}
    origin_opts = ["Anywhere"] + [k for k in ORIGIN_LABELS if counts.get(k)]
    origin = st.radio("Brands from", origin_opts, horizontal=True, key="s_origin",
                      format_func=lambda k: k if k == "Anywhere" else f"{ORIGIN_LABELS[k]} ({counts[k]:,})")
    photos_only = not E.is_demo

    html('<div id="matches"></div>' + T.step(3, "Your top picks"))
    if photos_only and not n_with_photo:
        st.warning("No product photos have been added yet, so there is nothing to show. Run "
                   "`python run.py fetch-images --from-links` and `python run.py fetch-images --limit 300` "
                   "in a second Command Prompt, then refresh this page.")
    n = ss.get("n_picks", 3)
    picks = P.recommend(E, ss.skin_type, concern, P.PRODUCT_TYPES[ptype], ss.budget, ss.sensitive, ss.fb_profile,
                        n=n * 40 if photos_only else n, origin=None if origin == "Anywhere" else origin,
                        avoid_groups=ctx["avoid_groups"])
    if photos_only and not picks.empty:
        picks = picks[[E.has_photo(p_) for p_ in picks.index]].head(n)
    if picks.empty:
        st.info("Nothing matches all of that yet. Try a higher budget or 'Anything' as the product type.")
    else:
        st.caption(f"For {ss.skin_type} skin" + (" (sensitive: fragrance & harsh ingredients filtered out)" if ss.sensitive else "")
                   + f" · up to ₹{ss.budget:,}" + (" · personalised with your ratings" if ss.fb_profile.feedback else ""))
        ids = list(picks.index)
        for r0 in range(0, len(ids), 3):
            cols = st.columns(3)
            for j, pid in enumerate(ids[r0:r0 + 3]):
                with cols[j]:
                    e = P.explain(E, pid, ss.skin_type)
                    html(T.pick_card(e, _brand(pid), _cat(pid), r0 + j, E.image_src(pid), picks.loc[pid, "helps_with"],
                                     E.buy_links(pid), demo=E.is_demo))
                    html(T.reviews_html(E.product_reviews(pid, ss.skin_type, k=1), "A reviewer says"))
                    b1, b2 = st.columns(2)
                    b1.button("View details", key=f"s_det_{pid}", type="primary", on_click=go_s(SCHECK, check=pid))
                    b2.button("Add to routine", key=f"s_add_{pid}", on_click=add_to_routine(pid))
                    b3, b4 = st.columns(2)
                    b3.button("I liked it", key=f"s_up_{pid}", on_click=rate(pid, "worked"))
                    b4.button("Not for me", key=f"s_dn_{pid}", on_click=rate(pid, "didnt_meet"))
        st.button("Show more options ↓", on_click=more_picks)
    st.caption("Picks are based on what thousands of reviewers with your skin type said, not a medical opinion. "
               "Your ratings personalise future picks.")

if page == SCHECK:
    html(T.section("Is this product right for me?", "right for me?", eyebrow="check a product"))
    q = st.text_input("Search all products by name, brand or ingredient", key="s_search",
                      placeholder="e.g. niacinamide serum, COSRX, Minimalist, sunscreen")
    if q.strip():
        hits = E.search_all(q, n=60)
        hits = sorted(hits, key=lambda p_: not E.has_photo(p_))        # products with a photo first
        if not hits:
            st.caption("No products match. Try a shorter word, a brand or an ingredient.")
        check_opts = hits or (photo_options or options)
    else:
        check_opts = photo_options or options
    if ss.get("check") not in check_opts:
        ss.pop("check", None)
        if ss.get("_p_check") in check_opts:
            ss["check"] = ss["_p_check"]
    pid = keep("check", st.selectbox(f"{len(check_opts):,} products" + (" found" if q.strip() else ""), check_opts,
                                     format_func=lambda p: labels[p] + ("" if E.has_photo(p) or E.is_demo else "  (no photo yet)"),
                                     key="check"))
    e = P.explain(E, pid, ss.skin_type)
    left, right = st.columns([3, 2])
    with left:
        html(T.pick_card(e, _brand(pid), _cat(pid), 0, E.image_src(pid), links=E.buy_links(pid), link_limit=8,
                         demo=E.is_demo))
        st.caption("Listed prices come from the datasets and may have changed; the shop shows today's price.")
        if e["quote"]:
            st.markdown(f"> “{e['quote']}”")
        html(T.reviews_html(E.product_reviews(pid, ss.skin_type, k=3), total=E.review_count(pid)))
        b1, b2, b3 = st.columns(3)
        b1.button("Add to my routine", type="primary", on_click=add_to_routine(pid))
        b2.button("I liked it", on_click=rate(pid, "worked"))
        b3.button("Not for me", on_click=rate(pid, "didnt_meet"))
    with right:
        st.markdown("#### Cheaper alternatives")
        d = E.find_dupes(pid, ss.skin_type, k=12)
        d["dupes"] = [x for x in d.get("dupes", []) if E.has_photo(x["product_id"]) or not n_with_photo][:3]
        if d["dupes"]:
            for x in d["dupes"]:
                _, words = P.match_words(x["p_suitable"])
                st.markdown(f"**{x['product'].split(' - ', 1)[-1]}**  \n₹{x['price_inr']:,} · saves ₹{x['saves_inr']:,} · {words}")
                st.button("See this one", type="primary", key=f"s_dupe_{x['product_id']}", on_click=go_s(SCHECK, check=x["product_id"]))
        else:
            st.caption("No cheaper close matches found.")
        ind = [x for x in E.active_dupes(pid, ss.skin_type, k=10) if E.has_photo(x["product_id"]) or not n_with_photo][:3]
        if ind:
            st.markdown("#### Cheaper Indian options")
            st.caption("Same product type with the same key actives. Indian listings often show only the key "
                       "ingredients, so this compares those rather than the full formula.")
            for x in ind:
                st.markdown(f"**{x['product'].split(' - ', 1)[-1]}**  \n₹{x['price_inr']:,} · saves ₹{x['saves_inr']:,} · "
                            f"shares {', '.join(P.friendly_ing(a) for a in x['shared_actives'])}")
                st.button("See this one", key=f"s_idupe_{x['product_id']}", on_click=go_s(SCHECK, check=x["product_id"]))
        best = E.best_skin_types(pid)
        st.markdown("#### Best suited to")
        st.write(", ".join(f"{k} skin" for k, v in sorted(best.items(), key=lambda kv: -kv[1])[:2]))
        with st.expander("Add a photo of this product"):
            st.caption("Use your own photo or one you have permission to use. It's saved on this computer only.")
            up = st.file_uploader("Product photo", type=["jpg", "jpeg", "png", "webp"], key=f"s_photo_{pid}")
            if up is not None and st.button("Save photo", key=f"s_photo_save_{pid}"):
                E.save_image(pid, up.getvalue())
                ss._toast = "Photo saved"
                st.rerun()
        with st.expander("Full ingredient list"):
            inci = E.products.loc[pid, "inci"] if "inci" in E.products else []
            st.write(", ".join(inci) if len(inci) else "n/a")

if page == SROUTINE:
    html(T.section("Build your perfect routine", "perfect", eyebrow="my routine",
                   sub="Tell us your limits and we'll pick the best combination for your skin."))
    c1, c2, c3 = st.columns(3)
    steps = c1.radio("How many steps?", [2, 3, 4, 5], index=2, horizontal=True, key="s_steps")
    total = c2.select_slider("Budget for the whole routine", [1500, 2500, 4000, 6000, 8000, 12000, 20000],
                             value=6000, format_func=lambda b: f"₹{b:,}", key="s_total")
    no_frag = c3.checkbox("No fragrance", value=ss.sensitive, key="s_nofrag")
    must = st.multiselect("Must include", categories,
                          default=[c for c in ["Cleansers", "Moisturizers", "Sunscreen"] if c in categories], key="s_must")
    r = E.build_routine(ss.skin_type, total, steps, must, ["fragrance"] if no_frag else [], [], ss.sensitive,
                        ss.fb_profile, allowed=set(photo_options) if photo_options else None)
    if r["steps"]:
        cols = st.columns(len(r["steps"]))
        for i, (c, x) in enumerate(zip(cols, r["steps"])):
            with c:
                e = P.explain(E, x["product_id"], ss.skin_type)
                html(f'<div class="ss-stephead"><span class="ss-step">{i + 1}</span>{x["when"]}</div>')
                html(T.product_card({"name": _name(x["product_id"]), "brand": _brand(x["product_id"]),
                                     "category": x["category"], "price_inr": x["price_inr"], "match": x["p_suitable"]},
                                    i, None, E.image_src(x["product_id"])))
                st.caption(e["verdict"] + (f" · has {e['pros'][0]}" if e["pros"] else ""))
        st.success(f"Total: **₹{r['total_cost_inr']:,}** of ₹{total:,}")
        if r["missing_required"]:
            st.warning("Couldn't fit " + ", ".join(r["missing_required"]) + " in this budget. Try a bigger budget.")
        for note in r["screening"]["notes"]:
            st.info(note)
        k1, k2 = st.columns(2)
        k1.button("Save as my routine", type="primary", on_click=use_routine([x["product_id"] for x in r["steps"]]))
        txt = (f"My SkinSense routine ({ss.skin_type} skin)\n\n" + "\n".join(
            f"{i + 1}. [{x['when']}] {labels[x['product_id']]} - Rs {x['price_inr']:,}" for i, x in enumerate(r["steps"]))
            + f"\n\nTotal: Rs {r['total_cost_inr']:,}\nBased on review data, not medical advice.\n")
        k2.download_button("Download routine", txt, file_name="my_skinsense_routine.txt")
    else:
        st.info("No routine fits. Try a bigger budget or fewer must-haves.")

    saved = getp("routine")
    st.markdown("#### My saved routine")
    if not ss.get("user"):
        st.caption("You're using SkinSense as a guest, so this routine is lost when you close the page. "
                   "Log out and create an account to keep it.")
    if saved:
        st.write(" → ".join(_name(p) for p in saved))
        cr = E.check_routine(saved, ss.sensitive)
        if cr["issues"]:
            for i in cr["issues"]:
                st.warning(f"**{' + '.join(i['products'])}** may not work well together. {i['reason']}. Suggestion: {i['suggestion']}.")
        else:
            st.success("No ingredient conflicts found in your routine.")
        st.button("Clear my routine", on_click=use_routine([]))
    else:
        st.caption("Nothing saved yet. Use Add to routine on any product, or save a routine above.")

# ================================================================== ASK SKINSENSE AND SKIN SCAN
# ------------------------------------------------------------------ Chat
if page == ASK:
    html(T.section("Ask SkinSense anything", "anything", eyebrow="your skincare advisor"))
    st.caption("Answers come from SkinSense's models, ingredient knowledge and real reviews.")
    ex_q = [f'Should I buy "{E.products.loc[options[0], "product_name"]}"? Any cheaper dupe?',
             "Can I use retinol with my AHA toner?", "What is niacinamide?"]
    cols = st.columns(len(ex_q))
    clicked = None
    for c, q in zip(cols, ex_q):
        if c.button(q[:55] + ("…" if len(q) > 55 else ""), key=f"ex_{q}"):
            clicked = q
    for m in ss.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("Ask about a product, an ingredient, or build a routine…") or clicked
    if q:
        ss.chat.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        ss.advisor.simple = True
        res = ss.advisor.ask(q)
        with st.chat_message("assistant"):
            st.markdown(res["answer"])
        ss.chat.append({"role": "assistant", "content": res["answer"]})
    if ss.chat and st.button("Clear chat"):
        ss.chat = []; ss.advisor = Advisor(E); st.rerun()

# ------------------------------------------------------------------ Skin Scan (experimental)
if page == SCAN:
    html(T.section("Skin scan", "scan", eyebrow="photo check"))
    st.caption("Upload a photo of your face and SkinSense suggests your skin type. It is a suggestion, not a "
               "diagnosis, and your own answer always comes first. Photos are analysed in memory and never stored.")
    up = st.file_uploader("Front-facing photo, natural light, no filters", type=["jpg", "jpeg", "png", "webp"])
    if up is not None:
        from PIL import Image
        rgb = np.array(Image.open(up).convert("RGB"))
        clf = get_classifier()
        res = SI.analyze(rgb, clf)
        c1, c2 = st.columns(2)
        c1.image(rgb, caption="Your photo")
        if not res["quality"]["ok"]:
            for msg in res["quality"]["issues"]:
                st.warning(msg)
        else:
            tone = res["tone"]
            for note in res["quality"].get("notes", []):
                st.info(note)
            if "prediction" in res:
                pr = res["prediction"]; guess = pr["skin_type"]
                st.metric("Suggested skin type (ViT)", guess.title(), f"{pr['confidence']:.0%} confidence")
                try:
                    c2.image(clf.gradcam(SI.crop_face(rgb, res["quality"]["face_box"])), caption="Grad-CAM")
                except Exception as ex_:
                    c2.info(f"Grad-CAM unavailable: {ex_}")
            else:
                h = res["heuristic"]; guess = h["skin_type"]
                st.metric("Indicative skin type (heuristic)", guess.title())
                c2.image(h["overlay"], caption="Detected shine")
            mapped = guess if guess in C.SKIN_TYPES else "normal"
            u1, u2 = st.columns(2)
            u1.button(f"Use '{mapped}' as my skin type", type="primary", on_click=set_skin(mapped))
            u2.button("See my picks", key="scan_picks", on_click=go_s(START))
            show_concerns(res, "scan_face")

_save_account()
