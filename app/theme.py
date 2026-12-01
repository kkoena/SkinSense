"""SkinSense visual theme: playful-clean skincare aesthetic.

Cream canvas, deep plum sections with wavy edges, lavender navigation, coral marquee strip,
lime pill buttons, uppercase grotesk headings with hand-written accent words, rounded cards
and sticker badges. Pure CSS/SVG: no external images.
"""
from __future__ import annotations

import html

CREAM = "#FFF8F3"
PLUM = "#3A0F1F"
LAVENDER = "#E9E3FF"
CORAL = "#F4876B"
LIME = "#E3F57A"
PINK = "#F7C6DC"
SKY = "#D6ECF7"
INK = "#2A0A16"
MUTED = "#7A5A66"

FONTS = ("https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700"
         "&family=Caveat+Brush&family=Unbounded:wght@500;700&display=swap")

_CSS_RAW = f"""
<style>
@import url('{FONTS}');
:root {{ --cream:{CREAM}; --plum:{PLUM}; --lav:{LAVENDER}; --coral:{CORAL}; --lime:{LIME};
        --pink:{PINK}; --sky:{SKY}; --ink:{INK}; --muted:{MUTED}; }}
html, body, [data-testid="stAppViewContainer"], .stApp {{ background: var(--cream) !important; color: var(--ink);
    font-family: 'Space Grotesk', system-ui, sans-serif; }}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.2rem; max-width: 1200px; }}
h1, h2, h3 {{ font-family: 'Unbounded', 'Space Grotesk', sans-serif !important; text-transform: uppercase;
    letter-spacing: .01em; color: var(--ink); font-weight: 700 !important; }}
h1 {{ font-size: 2.1rem !important; }} h2 {{ font-size: 1.45rem !important; }} h3 {{ font-size: 1.05rem !important; }}
.ss-script {{ font-family: 'Caveat Brush', cursive; text-transform: none; font-weight: 400; font-size: 1.25em;
    letter-spacing: 0; }}

/* sidebar = lavender panel */
[data-testid="stSidebar"] {{ background: var(--lav) !important; border-right: 0; }}
[data-testid="stSidebar"] * {{ color: var(--ink); }}

/* tabs = rounded segmented control (role selectors work across Streamlit versions) */
.stTabs [role="tablist"], .stTabs [data-baseweb="tab-list"] {{ background: var(--lav); border-radius: 999px;
    padding: 5px; gap: 4px; border: none !important; box-shadow: none !important; display: flex; }}
.stTabs [role="tab"], .stTabs [data-baseweb="tab"] {{ flex: 1 1 0; justify-content: center; border-radius: 999px !important;
    padding: 9px 16px !important; margin: 0 !important; font-size: .85rem; font-weight: 600; color: var(--plum);
    background: transparent; border: none !important; height: auto; transition: background .15s, color .15s; }}
.stTabs [role="tab"] p, .stTabs [data-baseweb="tab"] p {{ font-size: .85rem; font-weight: 600; margin: 0; }}
.stTabs [role="tab"]:hover {{ background: rgba(58, 15, 31, .08); }}
.stTabs [role="tab"][aria-selected="true"], .stTabs [aria-selected="true"] {{ background: var(--plum) !important;
    color: var(--cream) !important; border-radius: 999px !important; box-shadow: 0 2px 8px rgba(58, 15, 31, .25); }}
.stTabs [aria-selected="true"] p {{ color: var(--cream) !important; }}
.stTabs [role="tab"]:focus-visible {{ outline: 2px solid var(--coral); outline-offset: 2px; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
.stTabs [data-testid="stTabsTabHighlight"], .stTabs [data-testid="stTabsTabBorder"] {{ display: none !important; }}

/* buttons: clean, professional. primary = solid plum, secondary = white outline */
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {{
    background: #fff; color: var(--ink); border: 1px solid #E3D6DC; border-radius: 12px;
    font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: .86rem; letter-spacing: 0;
    text-transform: none; padding: .45rem .9rem; min-height: 40px; box-shadow: 0 1px 2px rgba(42,10,22,.06);
    transition: background .15s, border-color .15s, box-shadow .15s, transform .05s; }}
.stButton button p, .stDownloadButton button p {{ font-weight: 600; font-size: .86rem; }}
.stButton button:hover, .stDownloadButton button:hover {{ background: #FBF6FF; border-color: var(--plum);
    color: var(--plum); box-shadow: 0 2px 8px rgba(42,10,22,.08); }}
.stButton button:active, .stDownloadButton button:active {{ transform: translateY(1px); }}
.stButton button:focus:not(:active) {{ border-color: var(--plum); color: var(--ink); box-shadow: 0 0 0 3px rgba(58,15,31,.12); }}
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {{
    background: var(--plum); color: var(--cream); border-color: var(--plum); }}
.stButton button[kind="primary"] p, .stButton button[data-testid="stBaseButton-primary"] p {{ color: var(--cream); }}
.stButton button[kind="primary"]:hover, .stButton button[data-testid="stBaseButton-primary"]:hover {{
    background: #561A30; border-color: #561A30; color: var(--cream); }}
/* buttons inside a row fill their column evenly */
div[data-testid="stHorizontalBlock"] .stButton, div[data-testid="stHorizontalBlock"] .stDownloadButton,
div[data-testid="stHorizontalBlock"] .stButton > div, div[data-testid="stHorizontalBlock"] .stDownloadButton > div,
div[data-testid="stHorizontalBlock"] [data-testid="stTooltipHoverTarget"] {{ width: 100% !important; }}
div[data-testid="stHorizontalBlock"] .stButton button,
div[data-testid="stHorizontalBlock"] .stDownloadButton button {{ width: 100% !important; }}
/* compact rating buttons (Streamlit adds st-key-<widget key> classes) */
[class*="st-key-s_up_"] button, [class*="st-key-s_dn_"] button {{
    background: transparent; border: 1px solid transparent; color: var(--muted); min-height: 32px; font-size: .8rem;
    box-shadow: none; }}
[class*="st-key-s_up_"] button:hover, [class*="st-key-s_dn_"] button:hover {{
    background: var(--lav); color: var(--ink); border-color: transparent; }}
/* metrics = rounded sticker cards */
[data-testid="stMetric"] {{ background: #fff; border: 1px solid #EADFE3; border-radius: 18px; padding: 14px 16px;
    box-shadow: 0 4px 16px rgba(58,15,31,.06); }}
[data-testid="stMetricLabel"] p {{ text-transform: uppercase; font-size: .7rem !important; letter-spacing: .06em;
    font-weight: 700; color: var(--muted); }}
[data-testid="stMetricValue"] {{ font-family: 'Unbounded', sans-serif; font-size: 1.35rem !important; }}

/* inputs, tables, expanders, chat */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .stNumberInput input {{ border-radius: 14px !important;
    background: #fff !important; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ border-radius: 18px; overflow: hidden; border: 2px solid var(--lav); }}
[data-testid="stExpander"] {{ border-radius: 18px; border: 2px dashed var(--pink); background: #fff; }}
[data-testid="stChatMessage"] {{ background: #fff; border-radius: 20px; border: 2px solid var(--lav); }}
[data-testid="stAlert"] {{ border-radius: 18px; }}
[data-baseweb="tag"] {{ background: var(--pink) !important; border-radius: 999px !important; color: var(--ink) !important; }}

/* ---- custom components ---- */
.ss-marquee {{ background: var(--coral); border-radius: 10px; overflow: hidden; white-space: nowrap; margin-bottom: 10px;
    border: 2px solid var(--ink); }}
.ss-marquee span {{ display: inline-block; padding: 6px 0; font-weight: 700; font-size: .72rem; letter-spacing: .12em;
    text-transform: uppercase; color: var(--ink); animation: ss-scroll 28s linear infinite; }}
@keyframes ss-scroll {{ from {{ transform: translateX(0); }} to {{ transform: translateX(-50%); }} }}
.ss-nav {{ display:flex; align-items:center; justify-content:space-between; background: var(--lav); border-radius: 16px;
    padding: 10px 18px; margin-bottom: 14px; }}
.ss-logo {{ font-family: 'Unbounded', sans-serif; font-weight: 700; font-size: 1.35rem; color: var(--plum); letter-spacing: -.02em; }}
.ss-concerns {{ background:#fff; border:1px solid #EADFE3; border-radius:20px; padding:14px 16px; margin:10px 0; }}
.ss-concerns .ttl {{ font-family:'Unbounded',sans-serif; font-weight:700; color:var(--plum); font-size:.95rem; margin-bottom:6px; }}
.ss-concern {{ display:flex; flex-wrap:wrap; align-items:center; gap:8px; padding:7px 0; border-top:1px solid #F3ECEF; }}
.ss-concern:first-of-type {{ border-top:none; }}
.ss-concern .name {{ font-weight:600; color:var(--plum); }}
.ss-concern .lvl {{ border-radius:999px; padding:2px 10px; font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; }}
.ss-concern .lvl-r1 {{ background:#E9E3FF; color:#3A0F1F; }}
.ss-concern .lvl-r2 {{ background:#FFD9C9; color:#7A2E12; }}
.ss-concern .lvl-r3 {{ background:#3A0F1F; color:#FFF8F3; }}
.ss-concerns .how {{ font-size:.75rem; color:#8a7a80; margin-top:6px; }}
.ss-concern .why {{ width:100%; font-size:.82rem; color:#6b5a60; }}
.ss-buys {{ display:flex; flex-wrap:wrap; gap:6px; }}
a.ss-buy {{ display:inline-block; border:1px solid #E2D6DB; border-radius:999px; padding:3px 10px; font-size:.78rem;
    color:var(--plum) !important; text-decoration:none !important; background:#fff; }}
a.ss-buy:hover {{ border-color:var(--plum); background:var(--lav); }}
a.ss-buy b {{ font-weight:700; margin-left:3px; }}
a.ss-buy .muted {{ color:#8a7a80; margin-left:3px; }}
.ss-reviews {{ background:#fff; border:1px solid #EADFE3; border-radius:18px; padding:12px 14px; margin:10px 0; }}
.ss-reviews .ttl {{ font-weight:700; color:var(--plum); margin-bottom:4px; }}
.ss-reviews .rv {{ padding:7px 0; border-top:1px solid #F3ECEF; }}
.ss-reviews .rv:first-of-type {{ border-top:none; }}
.ss-reviews .meta {{ font-size:.75rem; color:#8a7a80; letter-spacing:.02em; }}
.ss-reviews .meta, .ss-reviews .txt {{ line-height:1.4; }}
.ss-reviews .txt {{ font-size:.86rem; color:#3A0F1F; }}
.ss-reviews .muted {{ color:#8a7a80; font-weight:400; font-size:.8rem; }}
.art.nophoto {{ display:flex; align-items:center; justify-content:center; background:#F6F1F3; color:#8a7a80;
    font-size:.8rem; letter-spacing:.03em; }}
.ss-auth {{ text-align: center; margin: 2.2rem 0 1.2rem; }}
.ss-auth .ss-logo {{ font-size: 2rem; }}
.ss-auth h2 {{ font-family: 'Unbounded', sans-serif; color: var(--plum); font-size: 1.45rem; margin: .6rem 0 .3rem; }}
.ss-auth p {{ color: #6b5a60; margin: 0; }}
.ss-logo i {{ font-family: 'Caveat Brush', cursive; font-style: normal; color: var(--coral); font-size: 1.15em; }}
.ss-chip {{ display:inline-block; background:#fff; border:2px solid var(--ink); border-radius:999px; padding:2px 10px;
    font-size:.7rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em; margin-left:6px; }}
.ss-chip.demo {{ background: var(--lime); }}

.ss-hero {{ position: relative; border-radius: 28px; padding: 46px 40px; overflow: hidden; margin-bottom: 8px;
    background:
      radial-gradient(circle at 72% 78%, rgba(249,198,220,.55) 0 20%, transparent 21%),
      radial-gradient(circle at 62% 12%, rgba(255,241,184,.65) 0 10%, transparent 11%),
      linear-gradient(100deg, rgba(58,15,31,.38) 0%, rgba(58,15,31,.10) 55%, transparent 70%),
      linear-gradient(135deg, #ee9a82 0%, #dc85ad 55%, #b9a2ee 100%); }}
.ss-hero .kicker {{ font-size:.75rem; letter-spacing:.18em; text-transform:uppercase; color:#fff; font-weight:700; }}
.ss-hero h1 {{ color:#fff !important; margin: 6px 0 14px 0; line-height:1.1; text-shadow: 0 2px 10px rgba(58,15,31,.35); }}
.ss-hero h1 .ss-script {{ color: var(--lime); }}
.ss-hero p {{ color:#fff; max-width: 520px; font-size: 1rem; font-weight: 500; text-shadow: 0 1px 6px rgba(58,15,31,.35); }}
.ss-pill {{ display:inline-block; background: #fff; color: var(--plum) !important; border-radius: 12px; padding: 10px 20px;
    font-weight: 600; font-size: .9rem; border: 0; box-shadow: 0 4px 14px rgba(58,15,31,.18); }}
.ss-sticker {{ position:absolute; right: 34px; top: 26px; width: 118px; height: 118px; border-radius: 50%;
    background: var(--sky); border: 2px solid var(--ink); display:flex; align-items:center; justify-content:center;
    text-align:center; font-size:.62rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase;
    transform: rotate(-12deg); color: var(--ink); padding: 14px; }}
.ss-sticker b {{ display:block; font-family:'Caveat Brush', cursive; font-size:1.6rem; text-transform:none;
    letter-spacing:0; color: var(--plum); }}

.ss-plum {{ background: var(--plum); color: var(--cream); padding: 26px 26px 30px; margin: -1px 0; }}
.ss-plum h2, .ss-plum h3 {{ color: var(--cream) !important; text-align:center; }}
.ss-plum .sub {{ text-align:center; color:#e9d6dd; font-size:.9rem; margin-top:-6px; margin-bottom:18px; }}
.ss-wave {{ display:block; width:100%; height:26px; margin: 0; }}

.ss-grid {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 16px; }}
.ss-card {{ background:#fff; border-radius: 22px; overflow:hidden; position:relative; }}
.ss-card .art {{ height: 150px; display:flex; align-items:center; justify-content:center; }}
.ss-card .art.photo {{ background: #fff; }}
.ss-card .art.photo img {{ max-height: 140px; max-width: 90%; object-fit: contain; }}
.ss-pick {{ background:#fff; border: 1px solid #EADFE3; border-radius: 20px; overflow: hidden;
    box-shadow: 0 6px 22px rgba(58,15,31,.07); margin-bottom: 6px; }}
.ss-pick .art {{ height: 190px; display:flex; align-items:center; justify-content:center; }}
.ss-pick .art svg {{ width: 150px; height: 150px; }}
.ss-pick .art.photo img {{ max-height: 180px; }}
.ss-pick .body {{ padding: 14px 16px 16px; min-height: 285px; }}
.ss-pick .title {{ font-weight: 700; text-transform: uppercase; font-size: .85rem; line-height: 1.25; }}
.ss-pick .brand {{ color: var(--muted); font-size: .78rem; margin-bottom: 8px; }}
.ss-verdict {{ display:inline-block; background: #EEF8C4; border: 0; border-radius: 999px; color: #2F4A0E;
    padding: 3px 10px; font-weight: 700; font-size: .8rem; margin: 4px 0 8px; }}
.ss-pick ul {{ margin: 8px 0 0 0; padding-left: 0; list-style: none; font-size: .84rem; }}
.ss-pick li {{ margin: 0; padding: 6px 0; border-top: 1px solid #F3ECEF; display: grid; grid-template-columns: 112px 1fr;
    gap: 8px; line-height: 1.35; }}
.ss-pick li .lbl {{ color: var(--muted); font-size: .72rem; text-transform: uppercase; letter-spacing: .05em;
    font-weight: 700; padding-top: 2px; }}
.ss-pick li.warn span:last-child {{ color: #8A3B12; }}
.ss-pick .muted {{ color: var(--muted); }}
.dot {{ display:inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; vertical-align: middle;
    background: #BFB3B9; }}
.dot.high {{ background: #3E9B4F; }} .dot.medium {{ background: #D9A21B; }} .dot.low {{ background: #C2412D; }}
.ss-verdict.great, .ss-verdict.good {{ background: #E7F4DC; color: #24561A; }}
.ss-verdict.fair {{ background: #FFF1D6; color: #7A5300; }}
.ss-verdict.poor {{ background: #FBE1DC; color: #8A2414; }}
.ss-verdict.none {{ background: #EFEAEC; color: var(--muted); }}
.ss-step {{ display:inline-flex; align-items:center; justify-content:center; width: 30px; height: 30px; border-radius: 50%;
    background: var(--plum); color: var(--cream); font-weight: 700; margin-right: 10px; font-family:'Unbounded', sans-serif; }}
.ss-stephead {{ display:flex; align-items:center; font-family:'Unbounded', sans-serif; font-weight:700;
    text-transform: uppercase; font-size: 1rem; margin: 14px 0 6px; color: var(--ink); }}
.ss-card .meta {{ padding: 10px 14px 14px; color: var(--ink); }}
.ss-card .name {{ font-weight:700; font-size:.78rem; text-transform:uppercase; letter-spacing:.03em; line-height:1.25;
    min-height: 2.5em; }}
.ss-card .brand {{ font-size:.72rem; color: var(--muted); }}
.ss-card .row {{ display:flex; justify-content:space-between; align-items:center; margin-top: 8px; font-weight:700; }}
.ss-match {{ background: #EEF8C4; color: #2F4A0E; border-radius:999px; padding:2px 9px; font-size:.72rem; }}
.ss-badge {{ position:absolute; top:10px; right:10px; background: var(--lime); border-radius: 50%; width: 58px; height: 58px;
    display:flex; align-items:center; justify-content:center; text-align:center; line-height:.95; padding: 6px;
    font-family:'Caveat Brush', cursive; font-size: .95rem;
    transform: rotate(12deg); border: 1.5px solid var(--ink); color: var(--ink); }}

.ss-split {{ display:grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 18px; }}
.ss-stripes {{ border-radius: 26px; padding: 30px; background: repeating-linear-gradient(90deg, #fff 0 14px, var(--lav) 14px 28px);
    color: var(--ink); }}
.ss-stripes h2 {{ line-height: 1.25; }}
.ss-bubbles {{ border-radius: 26px; min-height: 200px;
    background: radial-gradient(circle at 30% 40%, rgba(255,255,255,.7) 0 6%, transparent 7%),
                radial-gradient(circle at 65% 25%, rgba(255,255,255,.6) 0 4%, transparent 5%),
                radial-gradient(circle at 55% 70%, rgba(255,255,255,.55) 0 8%, transparent 9%),
                radial-gradient(circle at 80% 55%, rgba(255,255,255,.5) 0 3%, transparent 4%),
                linear-gradient(160deg, #f3b4a4, #d98aa6 60%, #b8678a); }}
.ss-section {{ margin: 6px 0 10px; }}
.ss-section .eyebrow {{ font-family:'Caveat Brush', cursive; font-size: 1.4rem; color: var(--coral); }}
.ss-note {{ color: var(--muted); font-size: .8rem; }}
/* page navigation (st.radio styled as pill tabs) */
div[data-testid="stRadio"] div[role="radiogroup"] {{ background: var(--lav); border-radius: 18px; padding: 6px;
    gap: 4px; flex-wrap: wrap; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label {{ border-radius: 999px; padding: 6px 12px !important;
    margin: 0 !important; cursor: pointer; transition: background .15s; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label > div:first-child {{ display: none !important; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label:hover {{ background: rgba(255,255,255,.7); }}
div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {{ background: var(--plum); }}
div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p {{ color: var(--cream) !important; }}
div[data-testid="stRadio"] div[role="radiogroup"] > label p {{ font-weight: 700; text-transform: uppercase;
    font-size: .74rem; letter-spacing: .04em; color: var(--ink); }}
/* page navigation with st.pills */
div[data-testid="stButtonGroup"] {{ background: var(--lav); border-radius: 18px; padding: 6px; }}
div[data-testid="stButtonGroup"] button {{ border-radius: 999px !important; border: 0 !important; background: transparent;
    box-shadow: none !important; padding: 4px 12px !important; min-height: 0 !important; }}
div[data-testid="stButtonGroup"] button p {{ font-weight: 700; text-transform: uppercase; font-size: .72rem;
    letter-spacing: .04em; color: var(--ink); }}
div[data-testid="stButtonGroup"] button:hover {{ background: rgba(255,255,255,.75) !important; }}
div[data-testid="stButtonGroup"] button[kind$="Active"], div[data-testid="stButtonGroup"] button[aria-checked="true"],
div[data-testid="stButtonGroup"] button[data-testid$="Active"] {{ background: var(--plum) !important; }}
div[data-testid="stButtonGroup"] button[kind$="Active"] p, div[data-testid="stButtonGroup"] button[aria-checked="true"] p,
div[data-testid="stButtonGroup"] button[data-testid$="Active"] p {{ color: var(--cream) !important; }}
/* radio fallback: hide the circles */
div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {{ display: none !important; }}
/* buttons inside columns fill their column */

/* plum product section = the innermost block that contains the marker */
div[data-testid="stVerticalBlock"]:has(.ss-plum-marker):not(:has(div[data-testid="stVerticalBlock"] .ss-plum-marker)) {{
    background: url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%201260%2030%22%20preserveAspectRatio%3D%22none%22%3E%3Cpath%20d%3D%22M0%2C0%20L1260%2C0%20L1260%2C16%20C1200%2C30%201140%2C2%201080%2C16%20C1020%2C30%20960%2C2%20900%2C16%20C840%2C30%20780%2C2%20720%2C16%20C660%2C30%20600%2C2%20540%2C16%20C480%2C30%20420%2C2%20360%2C16%20C300%2C30%20240%2C2%20180%2C16%20C120%2C30%2060%2C2%200%2C16%20Z%22%20fill%3D%22%23FFF8F3%22/%3E%3C/svg%3E") top / 100% 28px no-repeat,
                url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A//www.w3.org/2000/svg%22%20viewBox%3D%220%200%201260%2030%22%20preserveAspectRatio%3D%22none%22%3E%3Cpath%20d%3D%22M0%2C14%20C60%2C0%20120%2C28%20180%2C14%20C240%2C0%20300%2C28%20360%2C14%20C420%2C0%20480%2C28%20540%2C14%20C600%2C0%20660%2C28%20720%2C14%20C780%2C0%20840%2C28%20900%2C14%20C960%2C0%201020%2C28%201080%2C14%20C1140%2C0%201200%2C28%201260%2C14%20L1260%2C30%20L0%2C30%20Z%22%20fill%3D%22%23FFF8F3%22/%3E%3C/svg%3E") bottom / 100% 28px no-repeat, var(--plum);
    padding: 34px 22px 40px; gap: .7rem; }}
.ss-plum-head h2 {{ color: var(--cream) !important; text-align: center; margin-top: 10px; }}
.ss-plum-head .sub {{ text-align: center; color: #e9d6dd; font-size: .9rem; margin-top: -6px; }}
.ss-edge {{ margin: 0 -22px; line-height: 0; }}
.ss-edge svg {{ display: block; width: 100%; height: 26px; }}
div[data-testid="stVerticalBlock"]:has(.ss-plum-marker) .stButton button {{ font-size: .78rem; min-height: 34px;
    padding: .3rem .4rem; border-color: transparent; }}
div[data-testid="stVerticalBlock"]:has(.ss-plum-marker) .ss-card {{ margin-bottom: 2px; }}
a.ss-pill {{ text-decoration: none !important; }}
a.ss-pill:hover {{ transform: translate(-1px,-1px); }}
@media (max-width: 760px) {{ .ss-split {{ grid-template-columns: 1fr; }} .ss-sticker {{ display:none; }}
    .ss-hero {{ padding: 30px 22px; }} }}
</style>
"""

# Streamlit's markdown ends an HTML block at the first blank line, which would print the rest of
# the stylesheet as text. Keep it as one <style> block with no blank lines.
CSS = "\n".join(line for line in _CSS_RAW.splitlines() if line.strip())

CARD_COLORS = [(PINK, "#fff"), (SKY, "#fff"), (LAVENDER, "#fff"), ("#FFE3D3", "#fff"), ("#E7F7C9", "#fff")]


def _esc(s) -> str:
    return html.escape(str(s))


def wave(color: str = PLUM, flip: bool = False) -> str:
    path = ("M0,14 C60,30 120,-2 180,14 C240,30 300,-2 360,14 C420,30 480,-2 540,14 C600,30 660,-2 720,14 "
            "C780,30 840,-2 900,14 C960,30 1020,-2 1080,14 C1140,30 1200,-2 1260,14 L1260,30 L0,30 Z")
    tf = ' transform="rotate(180 630 15)"' if flip else ""
    return (f'<svg class="ss-wave" viewBox="0 0 1260 30" preserveAspectRatio="none">'
            f'<path d="{path}" fill="{color}"{tf}/></svg>')


def marquee(items: list[str]) -> str:
    text = "   •   ".join(items)
    return (f'<div class="ss-marquee"><span>•   {_esc(text)}   •   {_esc(text)}   •   {_esc(text)}   •   '
            f'{_esc(text)}</span></div>')


def nav(demo: bool) -> str:
    chip = '<span class="ss-chip demo">demo data</span>' if demo else '<span class="ss-chip">live model</span>'
    return (f'<div class="ss-nav"><div class="ss-logo">skin<i>sense</i></div>'
            f'<div><span class="ss-chip">explainable</span><span class="ss-chip">personalised</span>{chip}</div></div>')


def hero(skin_type: str, n_products: int) -> str:
    return f"""
<div class="ss-hero">
  <div class="ss-sticker"><div><b>evidence</b>first · gentle · honest</div></div>
  <div class="kicker">[ {_esc(skin_type)} skin · {n_products:,} products analysed ]</div>
  <h1>Skincare picks that<br>actually <span class="ss-script">get you</span></h1>
  <p>Preference predictions from real reviews, ingredient-level reasons, reaction signals and a
  confidence score on every answer.</p>
  <a class="ss-pill" href="#matches">Find my match ↓</a>
</div>"""


def section(title: str, script_word: str | None = None, eyebrow: str | None = None, sub: str | None = None) -> str:
    t = _esc(title)
    if script_word:
        t = t.replace(_esc(script_word), f'<span class="ss-script">{_esc(script_word)}</span>', 1)
    eb = f'<div class="eyebrow">{_esc(eyebrow)}</div>' if eyebrow else ""
    sb = f'<div class="ss-note">{_esc(sub)}</div>' if sub else ""
    return f'<div class="ss-section">{eb}<h2>{t}</h2>{sb}</div>'


def _art(category: str, i: int) -> str:
    bg, _ = CARD_COLORS[i % len(CARD_COLORS)]
    c1, c2 = (PLUM, CORAL) if i % 2 else (CORAL, PLUM)
    shapes = {
        "Cleansers": f'<rect x="44" y="18" width="32" height="92" rx="10" fill="#fff" stroke="{INK}" stroke-width="2"/>'
                     f'<rect x="50" y="8" width="20" height="14" rx="4" fill="{c1}"/>'
                     f'<rect x="50" y="48" width="20" height="34" rx="4" fill="{c2}" opacity=".85"/>',
        "Treatments": f'<rect x="40" y="44" width="40" height="66" rx="10" fill="#fff" stroke="{INK}" stroke-width="2"/>'
                      f'<rect x="52" y="22" width="16" height="24" rx="3" fill="{INK}"/>'
                      f'<ellipse cx="60" cy="18" rx="9" ry="7" fill="{c2}"/>'
                      f'<rect x="47" y="64" width="26" height="26" rx="5" fill="{c1}" opacity=".85"/>',
        "Moisturizers": f'<rect x="28" y="54" width="64" height="52" rx="12" fill="#fff" stroke="{INK}" stroke-width="2"/>'
                        f'<rect x="24" y="40" width="72" height="20" rx="8" fill="{c1}"/>'
                        f'<rect x="38" y="70" width="44" height="22" rx="5" fill="{c2}" opacity=".8"/>',
        "Sunscreen": f'<rect x="38" y="30" width="44" height="80" rx="14" fill="#fff" stroke="{INK}" stroke-width="2"/>'
                     f'<rect x="46" y="16" width="28" height="16" rx="5" fill="{c1}"/>'
                     f'<circle cx="60" cy="68" r="14" fill="{LIME}" stroke="{INK}" stroke-width="1.5"/>',
    }
    default = (f'<rect x="34" y="34" width="52" height="74" rx="12" fill="#fff" stroke="{INK}" stroke-width="2"/>'
               f'<rect x="42" y="22" width="36" height="14" rx="5" fill="{c1}"/>'
               f'<rect x="44" y="58" width="32" height="30" rx="6" fill="{c2}" opacity=".8"/>')
    return (f'<div class="art" style="background:{bg}"><svg width="120" height="120" viewBox="0 0 120 120">'
            f'{shapes.get(category, default)}</svg></div>')


def product_cards(rows: list[dict], badge_first: str | None = "new!") -> str:
    """rows: dicts with name, brand, category, price_inr, match (0-1)."""
    cards = []
    for i, r in enumerate(rows):
        badge = f'<div class="ss-badge">{_esc(badge_first)}</div>' if (i == 0 and badge_first) else ""
        cards.append(
            f'<div class="ss-card">{badge}{_art(r.get("category", ""), i)}<div class="meta">'
            f'<div class="name">{_esc(r["name"])}</div><div class="brand">{_esc(r.get("brand", ""))} · '
            f'{_esc(r.get("category", ""))}</div><div class="row"><span>₹{int(r["price_inr"]):,}</span>'
            f'<span class="ss-match">{r["match"]:.0%} match</span></div></div></div>')
    return f'<div class="ss-grid">{"".join(cards)}</div>'


def plum_section(title: str, script_word: str, sub: str, inner_html: str) -> str:
    t = _esc(title).replace(_esc(script_word), f'<span class="ss-script">{_esc(script_word)}</span>', 1)
    return (f'{wave(PLUM)}<div class="ss-plum"><h2>{t}</h2><div class="sub">{_esc(sub)}</div>{inner_html}</div>'
            f'{wave(PLUM, flip=True)}')


def split_promo() -> str:
    return f"""
<div class="ss-split">
  <div class="ss-stripes">
    <div style="font-size:.72rem;letter-spacing:.14em;text-transform:uppercase;font-weight:700">evidence-based skincare. finally.</div>
    <h2>For skin that <span class="ss-script">glows</span><br>with picks that are<br><span class="ss-script">honest &amp; explained</span></h2>
    <div class="ss-note">Every recommendation shows its ingredient reasons, review evidence and confidence.</div>
  </div>
  <div class="ss-bubbles"></div>
</div>"""


def product_card(r: dict, i: int, badge: str | None = None, img: str | None = None) -> str:
    """One card (used inside Streamlit columns so real buttons can sit under it).
    img: optional photo src (data URI or URL); falls back to the illustration."""
    b = f'<div class="ss-badge">{_esc(badge)}</div>' if badge else ""
    art = (f'<div class="art photo"><img referrerpolicy="no-referrer" loading="lazy" src="{html.escape(img, quote=True)}" alt="{_esc(r["name"])}"></div>'
           if img else _art(r.get("category", ""), i))
    return (f'<div class="ss-card">{b}{art}<div class="meta">'
            f'<div class="name">{_esc(r["name"])}</div><div class="brand">{_esc(r.get("brand", ""))} · '
            f'{_esc(r.get("category", ""))}</div><div class="row"><span>₹{int(r["price_inr"]):,}</span>'
            f'<span class="ss-match">{r["match"]:.0%} match</span></div></div></div>')


def plum_open(title: str, script_word: str, sub: str) -> str:
    t = _esc(title).replace(_esc(script_word), f'<span class="ss-script">{_esc(script_word)}</span>', 1)
    return (f'<span class="ss-plum-marker"></span><div id="matches"></div>'
            f'<div class="ss-plum-head"><h2>{t}</h2><div class="sub">{_esc(sub)}</div></div>')


def plum_close() -> str:
    return ""


def buy_html(links: list[dict], limit: int = 4) -> str:
    """'Where to buy' chips: the product page (with listed price) first, then shop searches."""
    out = []
    for l in links[:limit]:
        label = _esc(l["store"]) + (f' <b>{_esc(l["price"])}</b>' if l.get("price") else
                                    (' <span class="muted">check price</span>' if l["kind"] == "search" else ""))
        out.append(f'<a class="ss-buy" href="{html.escape(l["url"], quote=True)}" target="_blank" rel="noopener">{label}</a>')
    return "".join(out)


def reviews_html(reviews: list[dict], title: str = "What reviewers say", total: int | None = None) -> str:
    """Real review quotes with stars and the reviewer's skin type."""
    if not reviews:
        return (f'<div class="ss-reviews"><div class="ttl">{_esc(title)}</div>'
                '<div class="rv muted">No reviews yet for this product.</div></div>')
    items = []
    for r in reviews:
        stars = ("★" * r["rating"] + "☆" * (5 - r["rating"])) if r.get("rating") else ""
        tag = "Liked it" if r.get("liked") else ("Did not like it" if r.get("liked") is False else "")
        meta = " · ".join(x for x in [stars, f'{r["skin_type"]} skin' if r.get("skin_type") else "", tag,
                                      "Nykaa" if r.get("source") == "nykaa" else ""] if x)
        items.append(f'<div class="rv"><div class="meta">{_esc(meta)}</div><div class="txt">“{_esc(r["text"])}”</div></div>')
    more = f' <span class="muted">({total:,} in our data)</span>' if total else ""
    return f'<div class="ss-reviews"><div class="ttl">{_esc(title)}{more}</div>{"".join(items)}</div>'


def pick_card(e: dict, brand: str, category: str, i: int, img: str | None = None, helps: str = "",
              links: list[dict] | None = None, link_limit: int = 4, demo: bool = False) -> str:
    """Big plain-language recommendation card for Simple mode."""
    art = (f'<div class="art photo"><img referrerpolicy="no-referrer" loading="lazy" src="{html.escape(img, quote=True)}" alt="{_esc(e["product"])}"></div>'
           if img else ('<div class="art nophoto"><span>Photo not available yet</span></div>' if not demo
                        else _art(category, i)))
    def row(label, value, cls=""):
        return f'<li class="{cls}"><span class="lbl">{_esc(label)}</span><span>{value}</span></li>'
    items = []
    if e["pros"]:
        why = ", ".join(e["pros"])
        items.append(row("Why it fits", _esc(why[:1].upper() + why[1:])))
    if helps:
        items.append(row("Targets", _esc(helps)))
    if e.get("made_for"):
        made = e["made_for"] + " skin" + (f' · for {e["listed_concern"].lower()}' if e.get("listed_concern") else "")
        items.append(row("Listed for", _esc(made[:1].upper() + made[1:])))
    if e.get("ingredients_note") == "ingredients not listed":
        items.append(row("Ingredients", "Not listed by the retailer, so SkinSense cannot judge the formula", "warn"))
    elif e.get("ingredients_note"):
        items.append(row("Ingredients", _esc("Only the key ingredients are known (from the product name)")))
    if e["cons"]:
        items.append(row("Watch out for", _esc(", ".join(e["cons"])), "warn"))
    if e["liked"]:
        items.append(row("Reviewers like", _esc(", ".join(e["liked"]))))
    if e["disliked"]:
        items.append(row("Reviewers dislike", _esc(", ".join(e["disliked"])), "warn"))
    items.append(row("Irritation reports", _esc(e["risk_text"]), "warn" if e["risk"] in ("medium", "high", "elevated") else ""))
    items.append(row("Confidence", f'<span class="dot {e["confidence_level"]}"></span>{_esc(e["confidence_words"])} '
                                   f'<span class="muted">({int(e["reviews"]):,} reviews)</span>'))
    if links:
        items.append(f'<li class="buy"><span class="lbl">Where to buy</span><span class="ss-buys">{buy_html(links, link_limit)}</span></li>')
    name = e["product"].split(" - ", 1)[-1]
    p = "" if e["p"] != e["p"] else f' · {e["p"]:.0%}'
    return (f'<div class="ss-pick">{art}<div class="body"><div class="title">{_esc(name)}</div>'
            f'<div class="brand">{_esc(brand)} · {_esc(category)} · ₹{int(e["price_inr"]):,}</div>'
            f'<span class="ss-verdict {e["level"]}">{_esc(e["verdict"])}{p}</span><ul>{"".join(items)}</ul></div></div>')


def step(n: int, text: str) -> str:
    return f'<div class="ss-stephead"><span class="ss-step">{n}</span>{_esc(text)}</div>'
