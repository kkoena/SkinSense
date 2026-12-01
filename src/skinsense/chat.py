"""M7 - "Ask SkinSense": grounded AI chat advisor.

* Function calling: the LLM must call SkinSense tools (models) before answering.
* RAG: real review snippets are retrieved as evidence.
* Session profile memory: skin type, sensitivity, concerns, budget (Rs), routine.
* Guardrails: medical questions -> dermatologist; off-topic -> polite refusal.
* Climate-aware tips for Indian seasons.

Works with any OpenAI-compatible API (Groq, Gemini's OpenAI endpoint, OpenAI, Ollama):
    LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
Without an API key it falls back to a rule-based composer over the same tools,
so the demo always works offline.
"""
from __future__ import annotations

import json
import os
import re

from . import config as C
from .engine import SkinSenseEngine

MEDICAL = re.compile(
    r"\b(bleed\w*|infect\w*|pus|fever|blister\w*|open wound|anaphyla\w*|can'?t breathe|"
    r"difficulty breathing|swollen (face|lips?|eyes?|throat)|eczema|psoriasis|rosacea|"
    r"dermatitis|melanoma|mole|cancer|lesion|prescri\w*|isotretinoin|accutane|tretinoin|"
    r"antibiotic\w*|steroid\w*|pregnan\w*|breastfeed\w*|diagnos\w*|disease)\b", re.I)
SKINCARE = re.compile(
    r"\b(skin\w*|serums?|moisturi[sz]\w*|creams?|cleans\w*|toners?|sunscreens?|sun ?block|spf|acne|pimples?|"
    r"breakouts?|breaking out|zits?|bumps?|bumpy|whiteheads?|blackheads?|comedones?|spots?|marks?|scars?|"
    r"pores?|oily|oil|greasy|shiny|shine|dry|dryness|flaky|peeling|combination|sensitive|routine|products?|"
    r"ingredients?|retin\w*|niacinamide|salicylic|glycolic|lactic|azelaic|benzoyl|hyaluronic|acids?|vitamin|"
    r"dupes?|cheaper|buy|suit\w*|masks?|gel|lotion|exfoliat\w*|hydrat\w*|pigment\w*|tan|tanning|melasma|"
    r"wrinkles?|fine lines?|ageing|aging|glow\w*|red|redness|irritat\w*|itch\w*|rash|dark circles?|"
    r"under ?eye|puff\w*|eye bags?|forehead|chin|cheeks?|jawline|face|facial|purg\w*|patch test|"
    r"texture|dull\w*|uneven|sunburn)\b", re.I)

AVOID_WORDS = {"fragrance": r"(no|without|avoid|free of|hate)\W+(\w+\W+){0,2}(fragrance|perfume|scent)|fragrance[- ]free",
               "essential_oil": r"(no|without|avoid)\W+(\w+\W+){0,2}essential oils?",
               "drying_alcohol": r"(no|without|avoid)\W+(\w+\W+){0,2}alcohol|alcohol[- ]free",
               "comedogenic_oil": r"non[- ]comedogenic|(no|avoid)\W+(\w+\W+){0,2}(coconut|pore[- ]clogging)"}
CATEGORY_WORDS = {"Moisturizers": r"moisturi[sz]er|cream", "Treatments": r"serum|treatment|essence",
                  "Cleansers": r"cleanser|face ?wash", "Sunscreen": r"sunscreen|spf|sun",
                  "Eye Care": r"eye", "Masks": r"mask", "Toners": r"toner|mist"}

MEDICAL_REPLY = ("I can't give medical advice or diagnose skin conditions. Please consult a "
                 "dermatologist, especially if you're pregnant, on prescription treatment, or "
                 "have a persistent or worsening condition. If you have severe swelling or "
                 "difficulty breathing, seek emergency care immediately.")
OFF_TOPIC_REPLY = ("I'm SkinSense, a skincare advisor, so I can only help with skincare products, "
                   "ingredients and routines. Try asking whether a product suits your skin type.")


def climate_tips(text: str) -> list[str]:
    t = text.lower()
    tips = []
    if re.search(r"monsoon|humid|rain", t):
        tips.append("Monsoon/humid weather: switch to lightweight gel or water-based moisturisers "
                    "and non-comedogenic formulas; keep a gentle BHA for congestion.")
    if re.search(r"summer|heat|hot|\bmay\b|\bjune\b", t):
        tips.append("Summer: broad-spectrum SPF 50, reapplied every 2-3 hours outdoors; lighter "
                    "textures; niacinamide helps with oil control.")
    if re.search(r"winter|cold|delhi|december|january|dry weather|smog|pollution", t):
        tips.append("Dry North-Indian winter: add humectants (glycerin, hyaluronic acid) and "
                    "barrier lipids (ceramides); cut back exfoliation if skin feels tight. "
                    "Cleanse well on high-pollution days.")
    return tips


class Profile(dict):
    def update_from(self, text: str):
        t = text.lower()
        for st in C.SKIN_TYPES:
            if re.search(rf"\b{st}\b[\w\s,-]{{0,14}}\bskin\b|skin (type )?is\s+{st}\b|"
                         rf"\bi'?m\s+{st}\b|\bi am\s+{st}\b|skin type:?\s*{st}\b", t):
                self["skin_type"] = st
        if "sensitive" in t:
            self["sensitive"] = True
        m = re.search(r"(?:₹|rs\.?|inr|budget(?: of| is)?)\s*(\d[\d,]*)|(\d[\d,]*)\s*(?:₹|rs|rupees|inr)", t)
        if m:
            self["budget_inr"] = int((m.group(1) or m.group(2)).replace(",", ""))
        for concern in ["acne", "pigmentation", "dark spots", "wrinkles", "dullness", "redness",
                        "large pores", "dehydration"]:
            if concern in t:
                self.setdefault("concerns", set()).add(concern)
        return self


TOOLS = [
    {"type": "function", "function": {"name": "search_products",
        "description": "Find products in the catalogue by (partial) name or brand.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {"name": "predict_suitability",
        "description": "Calibrated probability that a product suits a skin type. May abstain.",
        "parameters": {"type": "object", "properties": {
            "product": {"type": "string"}, "skin_type": {"type": "string", "enum": C.SKIN_TYPES}},
            "required": ["product", "skin_type"]}}},
    {"type": "function", "function": {"name": "explain_prediction",
        "description": "Which ingredient groups raise or lower suitability (counterfactuals).",
        "parameters": {"type": "object", "properties": {
            "product": {"type": "string"}, "skin_type": {"type": "string", "enum": C.SKIN_TYPES}},
            "required": ["product", "skin_type"]}}},
    {"type": "function", "function": {"name": "get_reaction_risk",
        "description": "Reaction risk from review mining (breakouts, irritation) with evidence.",
        "parameters": {"type": "object", "properties": {
            "product": {"type": "string"}, "skin_type": {"type": "string", "enum": C.SKIN_TYPES}},
            "required": ["product", "skin_type"]}}},
    {"type": "function", "function": {"name": "find_dupes",
        "description": "Cheaper products with similar ingredients that suit the skin type.",
        "parameters": {"type": "object", "properties": {
            "product": {"type": "string"}, "skin_type": {"type": "string", "enum": C.SKIN_TYPES},
            "max_price_inr": {"type": "number"}}, "required": ["product", "skin_type"]}}},
    {"type": "function", "function": {"name": "check_routine",
        "description": "Check a list of products for ingredient conflicts.",
        "parameters": {"type": "object", "properties": {
            "products": {"type": "array", "items": {"type": "string"}},
            "sensitive": {"type": "boolean"}}, "required": ["products"]}}},
    {"type": "function", "function": {"name": "top_picks",
        "description": "Best-rated products for a skin type, optionally by category and budget.",
        "parameters": {"type": "object", "properties": {
            "skin_type": {"type": "string", "enum": C.SKIN_TYPES},
            "category": {"type": "string", "enum": ["Moisturizers", "Treatments", "Cleansers", "Sunscreen",
                                                     "Eye Care", "Masks", "Toners"]},
            "max_price_inr": {"type": "number"}}, "required": ["skin_type"]}}},
    {"type": "function", "function": {"name": "build_routine",
        "description": "Optimise a routine under budget, step limit, required categories and ingredient exclusions.",
        "parameters": {"type": "object", "properties": {
            "skin_type": {"type": "string", "enum": C.SKIN_TYPES}, "budget_inr": {"type": "number"},
            "max_steps": {"type": "integer"},
            "required": {"type": "array", "items": {"type": "string"}},
            "exclude_groups": {"type": "array", "items": {"type": "string"}},
            "owned": {"type": "array", "items": {"type": "string"}}}, "required": ["skin_type"]}}},
    {"type": "function", "function": {"name": "ingredient_info",
        "description": "Knowledge-graph lookup: an ingredient's functions, products, reaction and preference associations.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}},
    {"type": "function", "function": {"name": "compare_formulations",
        "description": "Compare two products' ingredient lists: shared/different ingredients and functions.",
        "parameters": {"type": "object", "properties": {"first": {"type": "string"}, "second": {"type": "string"}},
                       "required": ["first", "second"]}}},
    {"type": "function", "function": {"name": "review_profile",
        "description": "What reviewers say about a product by aspect (effectiveness, texture, application, value...).",
        "parameters": {"type": "object", "properties": {"product": {"type": "string"}}, "required": ["product"]}}},
    {"type": "function", "function": {"name": "search_reviews",
        "description": "Retrieve real customer review snippets as evidence.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}, "product": {"type": "string"}}, "required": ["query"]}}},
]

SYSTEM = """You are SkinSense, a skincare decision-support assistant. You predict consumer preference
patterns from reviews; you do not diagnose skin or guarantee safety. Rules:
1. ALWAYS call tools before giving product-specific advice. Only state facts that come from tool
   results or retrieved reviews. If a tool abstains or a product is not found, say so honestly.
2. Use the user's profile (skin type, sensitivity, budget in Rs, routine). If skin type is unknown, ask.
3. Give a clear recommendation, the main ingredient reasons, reaction risk, the confidence level and
   its reasons, and a cheaper option when relevant. Quote at most 1-2 short review snippets as evidence. Prices in Rs.
4. Never diagnose or give medical advice; refer medical concerns to a dermatologist.
5. Be concise (under 180 words). Mention that results are statistical, not guarantees.
6. Write in plain, everyday language for non-experts: no percentages, "pts", model or statistics terms, and no
   ingredient-group codes (say "salicylic acid", not "bha"). Lead with a direct answer (yes / no / good match)."""


class Advisor:
    def __init__(self, engine: SkinSenseEngine):
        self.engine = engine
        self.profile = Profile()
        self.history: list[dict] = []
        self.simple = True            # plain-language answers (Simple mode); Expert mode shows the numbers
        self.client = None
        key = os.getenv(C.LLM_API_KEY_ENV)
        if key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=key, base_url=os.getenv(C.LLM_BASE_URL_ENV) or None)
                self.model = os.getenv(C.LLM_MODEL_ENV, "llama-3.3-70b-versatile")
            except ImportError:
                self.client = None

    # ------------------------------------------------------------------ tools
    def call_tool(self, name: str, args: dict):
        e = self.engine
        if name == "search_products":
            return e.search_products(args["query"])
        if name == "predict_suitability":
            return e.predict_suitability(args["product"], args["skin_type"])
        if name == "explain_prediction":
            return e.explain_prediction(args["product"], args["skin_type"])
        if name == "get_reaction_risk":
            return e.get_reaction_risk(args["product"], args["skin_type"])
        if name == "find_dupes":
            return e.find_dupes(args["product"], args["skin_type"],
                                max_price_inr=args.get("max_price_inr") or self.profile.get("budget_inr"))
        if name == "check_routine":
            return e.check_routine(args["products"], args.get("sensitive", self.profile.get("sensitive", False)))
        if name == "top_picks":
            return e.top_picks(args["skin_type"], args.get("category"),
                               args.get("max_price_inr") or self.profile.get("budget_inr"))
        if name == "build_routine":
            return e.build_routine(args.get("skin_type") or self.profile.get("skin_type", "normal"),
                                   args.get("budget_inr") or self.profile.get("budget_inr", 3000),
                                   args.get("max_steps", 4), args.get("required"), args.get("exclude_groups"),
                                   args.get("owned") or self.profile.get("routine"),
                                   self.profile.get("sensitive", False), self.profile.get("feedback_profile"))
        if name == "ingredient_info":
            return e.ingredient_info(args["name"])
        if name == "compare_formulations":
            return e.compare_formulations(args["first"], args["second"])
        if name == "review_profile":
            return e.review_profile(args["product"])
        if name == "search_reviews":
            return e.evidence(args["query"], product=args.get("product"))
        return {"error": f"unknown tool {name}"}

    # ------------------------------------------------------------------ main entry
    def ask(self, message: str) -> dict:
        self.profile.update_from(message)
        if MEDICAL.search(message):
            return {"answer": MEDICAL_REPLY, "tool_calls": [], "mode": "guardrail"}
        if re.fullmatch(r"\W*(hi|hello|hey|hii+|namaste|good (morning|evening|afternoon)|thanks?( you)?|thank u|ok(ay)?)\W*",
                        message.lower()):
            return {"answer": "Hi! I'm SkinSense. Tell me your skin type and what's bothering your skin (for example "
                              "\"small bumps on my forehead\" or \"dark spots\"), or ask about a product or "
                              "ingredient.", "tool_calls": [], "mode": "offline"}
        product = self._find_product(message)
        if not SKINCARE.search(message) and product is None:
            return {"answer": OFF_TOPIC_REPLY, "tool_calls": [], "mode": "guardrail"}
        if self.client is not None:
            try:
                return self._ask_llm(message)
            except Exception as ex:  # network/API problems -> offline composer
                out = self._ask_rules(message, product)
                out["note"] = f"LLM unavailable ({type(ex).__name__}); used offline advisor."
                return out
        if self.simple:
            return self._ask_plain(message, product)
        return self._ask_rules(message, product)

    # ------------------------------------------------------------------ plain-language answers (Simple mode)
    ACTIVE_NAMES = {"retinoid": "retinol", "aha": "AHA exfoliating acids (glycolic, lactic)",
                    "bha": "salicylic acid", "pha": "PHA", "vitamin_c": "vitamin C",
                    "benzoyl_peroxide": "benzoyl peroxide", "niacinamide": "niacinamide"}

    def _ask_plain(self, message: str, product: str | None) -> dict:
        from . import plain as P
        from .routine import check_ingredient_combo, groups_in_text
        t = message.lower()
        skin = self.profile.get("skin_type")
        calls, parts = [], []

        def run(name, **args):
            res = self.call_tool(name, args)
            calls.append({"tool": name, "args": args, "result": res})
            return res

        def plainify(txt: str) -> str:
            for a, b in (("retinoids", "retinol products"), ("retinoid", "retinol"), ("AHA", "glycolic/lactic acid"),
                         ("BHA", "salicylic acid"), ("PHA", "gluconolactone"), ("actives", "active ingredients")):
                txt = re.sub(rf"\b{a}\b", b, txt)
            return txt

        def done(text_parts, footer=False, general=False, jargon=False):
            if jargon:                       # rule text uses codes like "retinoid"; product names are left untouched
                text_parts = [plainify(x) for x in text_parts]
            if footer:
                text_parts.append("_General skincare guidance, not medical advice._" if general else
                                  "_Based on what reviewers with your skin type said, not medical advice._")
            answer = "\n\n".join(text_parts)
            self.history += [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
            return {"answer": answer, "tool_calls": calls, "mode": "offline"}

        def short(p):
            return self.engine.name(p).split(" - ", 1)[-1] if p else ""

        # 1. build a routine
        if re.search(r"\b(build|create|make|plan|design|suggest|give)\b.{0,25}\broutine\b", t):
            if not skin:
                return done(["Happy to help. What's your skin type: oily, dry, combination or normal?"])
            req = [c for c, kw in CATEGORY_WORDS.items() if re.search(kw, t)] or None
            excl = [g for g, kw in AVOID_WORDS.items() if re.search(kw, t)]
            steps = re.search(r"(\d)\s*(steps?|products?)", t)
            budget = int(self.profile.get("budget_inr", 3000))
            r = run("build_routine", skin_type=skin, budget_inr=budget,
                    max_steps=int(steps.group(1)) if steps else 4, required=req, exclude_groups=excl)
            if not r["steps"]:
                return done(["I couldn't fit a routine into that budget. Try a higher budget or fewer steps."])
            when = {"am": "Morning", "pm": "Night", "am & pm": "Morning & night", "am/pm": "Morning & night"}
            lines = [f"{i + 1}. **{when.get(str(x['when']).lower(), str(x['when']).title())}** – "
                     f"{x['category'].rstrip('s')}: {x['product']} (₹{x['price_inr']:,})"
                     for i, x in enumerate(r["steps"])]
            parts.append(f"Here's a simple routine for **{skin} skin**, ₹{r['total_cost_inr']:,} in total:\n" + "\n".join(lines))
            tips = climate_tips(message)
            if tips:
                parts.append("Tip: " + " ".join(tips))
            return done(parts, footer=True)

        # 2. can I use X with Y?
        named = groups_in_text(message)
        if len(named) >= 2 and re.search(r"together|with|and|layer|combine|mix|same time|both", t):
            issues = check_ingredient_combo(named, self.profile.get("sensitive", False))
            calls.append({"tool": "check_ingredient_combo", "args": {"groups": named}, "result": issues})
            names = [self.ACTIVE_NAMES.get(g, g.replace("_", " ")) for g in named]
            pair = " and ".join(names)
            if not issues:
                parts.append(f"**Yes**, {pair} can be used together.")
                parts.append("Add one new product at a time and patch test it on a small area first.")
            else:
                strong = any(i["severity"] in ("high", "medium") for i in issues)
                parts.append(f"**{'Better not at the same time' if strong else 'Yes, but not at the same time'}.** "
                             + issues[0]["reason"] + ".")
                parts.append("**What to do:** " + " ".join(sorted({i["suggestion"].rstrip(".") + "." for i in issues})))
                if not strong:
                    parts.append("If your skin handles both well, you can slowly try them closer together.")
            parts.append("Always use sunscreen in the day when you use acids or retinol.")
            return done(parts, footer=True, general=True, jargon=True)

        from . import skin_knowledge as K

        def photo_ok(pid):
            return self.engine.is_demo or self.engine.has_photo(pid)

        def products_for(concern=None, ptype=None, term=None, n=3):
            st_ = skin or "normal"
            if term:
                ids = [p_ for p_ in self.engine.search_all(term, n=300) if photo_ok(p_)]
                in_name = lambda p_: term.lower() in self.engine.name(p_).lower()   # noqa: E731
                scored = [(in_name(p_), self.engine.suit(p_, st_)[0], p_) for p_ in ids]
                scored = [x for x in scored if x[1] == x[1]]
                scored.sort(reverse=True)
                return [(p_, P.match_words(v)[1]) for _, v, p_ in scored[:n]]
            try:
                df = P.recommend(self.engine, st_, concern or "Just the basics", P.PRODUCT_TYPES.get(ptype or "Anything"),
                                 self.profile.get("budget_inr"), self.profile.get("sensitive", False), n=n * 30)
            except Exception:
                return []
            df = df[[photo_ok(p_) for p_ in df.index]].head(n)
            return [(p_, P.match_words(df.loc[p_, "general"])[1]) for p_ in df.index]

        def product_lines(items, heading):
            if not items:
                return None
            return heading + "\n" + "\n".join(
                f"- {self.engine.name(p_)} (₹{int(self.engine.products.loc[p_, 'price_inr']):,})" for p_, _ in items)

        def one_review(words, must=()):
            try:
                ev = self.engine.evidence(words, k=12)
            except Exception:
                return None
            for e_ in ev:
                txt = " ".join(str(e_["text"]).split())
                if must and not any(m_ in txt.lower() for m_ in must):
                    continue                 # only a review that talks about the same thing
                if 40 <= len(txt) <= 220:
                    return f"_One reviewer said:_ “{txt}”"
            return None

        # 3. how to use one active ("can I use retinol, I'm 20")
        act = K.find_active(message)
        asks_use = re.search(r"can i|should i|how (do i|to|should i)|is it (ok|okay|safe|fine)|start|use|good for|"
                             r"worth|benefit|what does|what is|at my age|\bage\b|i'?m \d|years? old", t)
        if act and asks_use and not product:
            age = K.age_from_text(message)
            if act["key"] == "retinoid" and age is not None:
                if age < 18:
                    parts.append(f"At {age}, it's best to keep your routine gentle and skip over-the-counter "
                                 "retinol unless a dermatologist suggests it. For spots, salicylic acid or "
                                 "niacinamide are good, gentler options.")
                else:
                    parts.append(f"**Yes**, at {age} you can use retinol. It's mainly useful at your age for "
                                 "breakouts, uneven texture and marks; anti-ageing isn't urgent yet, so a low "
                                 "strength is plenty.")
            elif re.search(r"can i|should i|is it (ok|okay|safe|fine)", t):
                parts.append(f"**Yes**, most people can use {act['title'].split(' (')[0].lower()} if they start slowly.")
            parts.append(f"**{act['title']}**")
            parts += act["answer"]
            if skin:
                term = {"retinoid": "retinol", "bha": "salicylic", "aha": "glycolic", "vitamin_c": "vitamin c",
                        "hyaluronic": "hyaluronic", "azelaic": "azelaic", "benzoyl_peroxide": "benzoyl",
                        "niacinamide": "niacinamide"}.get(act["key"], act["key"])
                pl = product_lines(products_for(term=term, n=3), f"**Products with it that suit {skin} skin:**")
                if pl:
                    parts.append(pl)
            else:
                parts.append("Tell me your skin type (oily, dry, combination or normal) and I'll suggest products with it.")
            return done(parts, footer=True, general=True)

        # 4. a skin concern ("small bumps on my forehead")
        con = K.find_concern(message) if not product else None
        if con:
            if skin and re.search(r"\bi (have|got)\b|my skin is", t) and skin in t:
                parts.append(f"Got it: **{skin} skin**.")
            parts += con["answer"]
            items = products_for(concern=con["concern"], ptype=con["product_type"], n=3) if (con["concern"] or con["product_type"]) else []
            pl = product_lines(items, f"**Products that may help{f' ({skin} skin)' if skin else ''}:**")
            if pl:
                parts.append(pl)
            if not skin and items:
                parts.append("Tell me your skin type for picks that suit you better.")
            for p_, _ in items[:2]:            # supplement: a liked review of a suggested product, on this topic
                rv = [r_ for r_ in self.engine.product_reviews(p_, skin, k=6)
                      if r_.get("liked") is not False and 40 <= len(r_["text"]) <= 240
                      and (not con.get("keywords") or any(k_ in r_["text"].lower() for k_ in con["keywords"]))]
                if rv:
                    parts.append(f"_A reviewer of {self.engine.name(p_).split(' - ', 1)[-1]} said:_ “{rv[0]['text']}”")
                    break
            return done(parts, footer=True, general=True)

        # 5. ingredient question
        m_ing = re.search(r"(what is|what's|what does|tell me about|info on|is)\s+([a-z][a-z \-]{3,40}?)(\s+do|\s+good|\s+safe|\?|$)", t)
        if m_ing and not product and self.engine.kg is not None:
            info = self.engine.ingredient_info(m_ing.group(2).strip())
            if "error" not in info:
                calls.append({"tool": "ingredient_info", "args": {"name": m_ing.group(2).strip()}, "result": info})
                uses = [P.ING_USES[f] for f in info["functions"] if f in P.ING_USES]
                does = "; ".join(dict.fromkeys(uses)) or ", ".join(P.friendly(f) for f in info["functions"]) \
                    or "general skincare"
                parts.append(f"**{info['ingredient'].title()}** is mainly used for {does}.")
                if info["n_products"]:
                    parts.append(f"It's in {info['n_products']:,} products we know, mostly "
                                 f"{', '.join(str(c).lower() for c in list(info['top_categories'])[:3])}.")
                if info["reaction_associations"]:
                    who = sorted({a["skin_type"] for a in info["reaction_associations"]} - {"all"})
                    whom = f"with {' and '.join(who)} skin " if who else ""
                    parts.append(f"Some people {whom}reported irritation with products containing it, "
                                 "so patch test first.")
                return done(parts)

        # 4. one product
        if product and not skin:
            return done(["What's your skin type: oily, dry, combination or normal? Then I can tell you if "
                         f"**{short(product)}** suits you. You can also find out on the Skin scan page."])
        if product and skin:
            run("predict_suitability", product=product, skin_type=skin)
            e = P.explain(self.engine, product, skin)
            parts.append(f"**{e['product']}** (₹{e['price_inr']:,})")
            if e["abstain"] or e["confidence_level"] in ("low", "none"):
                parts.append(f"**{e['verdict']}** for {skin} skin, but we're not very sure: not many people "
                             "with your skin type have reviewed it.")
            else:
                parts.append(f"**{e['verdict']}** for {skin} skin.")
            if e["pros"]:
                parts.append("**Good for you:** " + ", ".join(e["pros"]) + ".")
            if e["cons"]:
                parts.append("**Might not suit you:** " + ", ".join(e["cons"]) + ".")
            if e["liked"] or e["disliked"]:
                line = []
                if e["liked"]:
                    line.append("people liked the " + ", ".join(e["liked"]))
                if e["disliked"]:
                    line.append("some didn't like the " + ", ".join(e["disliked"]))
                parts.append("**Reviewers:** " + "; ".join(line) + ".")
            parts.append("**Irritation:** " + e["risk_text"] + ".")
            if re.search(r"dupe|cheaper|alternative|similar|afford|budget|save", t) or e["level"] == "poor":
                d = run("find_dupes", product=product, skin_type=skin)
                if d.get("dupes"):
                    x = d["dupes"][0]
                    parts.append(f"**Cheaper option:** {x['product']} (₹{x['price_inr']:,}, you save ₹{x['saves_inr']:,}).")
            return done(parts, footer=True)

        # 5. recommendations
        if re.search(r"recommend|suggest|best|which .*(buy|use)|looking for|need a|good .* for", t):
            if not skin:
                return done(["What's your skin type: oily, dry, combination or normal? Then I'll suggest products."])
            cat = next((c for c, kw in CATEGORY_WORDS.items() if re.search(kw, t)), None)
            picks = run("top_picks", skin_type=skin, category=cat, max_price_inr=self.profile.get("budget_inr"))
            if not picks:
                return done(["I couldn't find good matches within your budget. Try a higher budget."])
            parts.append(f"Good picks for **{skin} skin**" + (f" ({cat.lower()})" if cat else "") + ":\n" + "\n".join(
                f"{i + 1}. {p['name']} (₹{p['price_inr']:,}) – {P.match_words(p['p_suitable'])[1].lower()}"
                for i, p in enumerate(picks)))
            return done(parts, footer=True)

        # 8. anything else
        if self.profile.get("skin_type") and re.fullmatch(r"\W*(i\s*(have|got|'ve got)|my skin is)\s+[a-z ]+skin\W*", t):
            return done([f"Got it: **{skin} skin**. Ask me about a product, an ingredient, or say "
                         "\"build me a routine\"."])
        parts.append("I'm not sure I understood that. You can ask me things like:\n"
                     "- \"I have small bumps on my forehead, what should I do?\"\n"
                     "- \"Can I use retinol? I'm 20\"\n"
                     "- \"Can I use vitamin C and salicylic acid together?\"\n"
                     "- \"Is <product name> good for oily skin?\"\n"
                     "- \"Build me a routine under ₹2000\"")
        return done(parts)

    # ------------------------------------------------------------------ LLM mode
    def _ask_llm(self, message: str) -> dict:
        prof = {k: (sorted(v) if isinstance(v, set) else v) for k, v in self.profile.items()
                if k != "feedback_profile"}
        msgs = [{"role": "system", "content": SYSTEM + f"\nUser profile: {json.dumps(prof)}"}]
        msgs += self.history[-8:] + [{"role": "user", "content": message}]
        calls = []
        for _ in range(6):
            resp = self.client.chat.completions.create(model=self.model, messages=msgs,
                                                       tools=TOOLS, temperature=0.2)
            m = resp.choices[0].message
            if not m.tool_calls:
                answer = m.content or ""
                tips = climate_tips(message)
                if tips and "weather" not in answer.lower():
                    answer += "\n\n**Seasonal tip:** " + " ".join(tips)
                self.history += [{"role": "user", "content": message},
                                 {"role": "assistant", "content": answer}]
                return {"answer": answer, "tool_calls": calls, "mode": "llm"}
            msgs.append({"role": "assistant", "content": m.content or "",
                         "tool_calls": [tc.model_dump() for tc in m.tool_calls]})
            for tc in m.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                result = self.call_tool(tc.function.name, args)
                calls.append({"tool": tc.function.name, "args": args, "result": result})
                msgs.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, default=str)[:6000]})
        return {"answer": "Sorry, I couldn't complete that request.", "tool_calls": calls, "mode": "llm"}

    # ------------------------------------------------------------------ offline mode
    def _find_product(self, message: str) -> str | None:
        found = self.engine.find_in_text(message, 1)
        if found:
            return found[0]
        for q in re.findall(r"[\"'“”‘’]([^\"'“”‘’]{4,})[\"'“”‘’]", message):
            pid = self.engine.resolve(q)
            if pid:
                return pid
        return None

    def _ask_rules(self, message: str, product: str | None) -> dict:
        t = message.lower()
        skin = self.profile.get("skin_type")
        calls, parts = [], []

        def run(name, **args):
            res = self.call_tool(name, args)
            calls.append({"tool": name, "args": args, "result": res})
            return res

        if re.search(r"\b(build|create|make|plan|design|suggest|give)\b.{0,25}\broutine\b", t):
            if not skin:
                parts.append("What's your skin type (oily, dry, combination or normal)? Then I can build a routine.")
            else:
                req = [c for c, kw in CATEGORY_WORDS.items() if re.search(kw, t)] or None
                excl = [g for g, kw in AVOID_WORDS.items() if re.search(kw, t)]
                steps = re.search(r"(\d)\s*(steps?|products?)", t)
                r = run("build_routine", skin_type=skin, budget_inr=self.profile.get("budget_inr", 3000),
                        max_steps=int(steps.group(1)) if steps else 4, required=req, exclude_groups=excl)
                if r["steps"]:
                    parts.append(f"**Optimised routine for {skin} skin** (₹{r['total_cost_inr']:,} of "
                                 f"₹{int(self.profile.get('budget_inr', 3000)):,}):\n" + "\n".join(
                                     f"{i + 1}. [{x['when']}] {x['product']} ({x['category']}, ₹{x['price_inr']:,}, "
                                     f"{x['p_suitable']:.0%} preference match)" for i, x in enumerate(r["steps"])))
                    if r["missing_required"]:
                        parts.append("Couldn't fit within budget: " + ", ".join(r["missing_required"]) + ".")
                    if excl:
                        parts.append("Excluded: " + ", ".join(e.replace("_", " ") for e in excl) + ".")
                else:
                    parts.append("No routine fits those constraints; try a higher budget.")
            tips = climate_tips(message)
            if tips:
                parts.append("**Seasonal tip:** " + " ".join(tips))
            parts.append("_Preference optimisation from review data, not medical advice._")
            answer = "\n\n".join(parts)
            self.history += [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
            return {"answer": answer, "tool_calls": calls, "mode": "offline"}
        m_ing = re.search(r"(what is|what's|what does|tell me about|info on|is)\s+([a-z][a-z \-]{3,40}?)(\s+do|\s+good|\s+safe|\?|$)", t)
        if m_ing and not product and self.engine.kg is not None:
            info = self.engine.ingredient_info(m_ing.group(2).strip())
            if "error" not in info:
                calls.append({"tool": "ingredient_info", "args": {"name": m_ing.group(2).strip()}, "result": info})
                line = (f"**{info['ingredient'].title()}**: functions: {', '.join(f.replace('_', ' ') for f in info['functions']) or 'not mapped'}; "
                        f"found in {info['n_products']} products ({', '.join(info['top_categories'])}).")
                if info["preference_associations"]:
                    line += " Associated with preference: " + ", ".join(
                        f"{a['skin_type']} {a['effect_pp']:+.1f} pts" for a in info["preference_associations"][:4]) + "."
                if info["reaction_associations"]:
                    line += " Reaction-report signal for: " + ", ".join(
                        sorted({a['skin_type'] for a in info["reaction_associations"]})) + " skin."
                parts.append(line + " _(statistical associations, not proof of cause)_")
                answer = "\n\n".join(parts)
                self.history += [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
                return {"answer": answer, "tool_calls": calls, "mode": "offline"}
        if re.search(r"routine|together|layer|combine|mix|use .* with", t):
            names = [self.engine.name(p) for p in self._all_products(message)]
            from .routine import check_ingredient_combo, groups_in_text
            named = groups_in_text(message)
            if len(names) < 2 and len(named) >= 2:
                issues = check_ingredient_combo(named, self.profile.get("sensitive", False))
                calls.append({"tool": "check_ingredient_combo", "args": {"groups": named}, "result": issues})
                if issues:
                    parts.append("**Ingredient check:** " + " ".join(
                        f"{i['conflict'].replace('_', ' ')} ({i['severity']}): {i['reason']}. Suggestion: {i['suggestion']}."
                        for i in issues))
                else:
                    parts.append(f"No known conflict between {' and '.join(g.replace('_', ' ') for g in named)}; "
                                 "introduce new actives one at a time and patch test.")
            if len(names) >= 2:
                r = run("check_routine", products=names,
                        sensitive=self.profile.get("sensitive", False))
                if r["issues"]:
                    parts.append("**Routine check:** " + "; ".join(
                        f"{' + '.join(i['products'])}: {i['conflict']} ({i['severity']}). {i['suggestion']}."
                        for i in r["issues"]))
                else:
                    parts.append("**Routine check:** no ingredient conflicts found.")
        if product and not skin:
            parts.append("What's your skin type (oily, dry, combination or normal)? "
                          "You can also use the Skin Scan tab.")
        elif product and skin:
            s = run("predict_suitability", product=product, skin_type=skin)
            if s.get("abstain"):
                parts.append(f"**{s['product']}** (₹{s['price_inr']}): borderline for {skin} skin "
                             f"(~{s['p_suitable']:.0%}). Not enough evidence for a confident call "
                             f"({s['abstain_reason']}), so check the reasons and reviews below.")
            else:
                verdict = ("a good match" if s["p_suitable"] >= 0.75 else
                           "a reasonable option" if s["p_suitable"] >= 0.6 else "probably not ideal")
                parts.append(f"**{s['product']}** (₹{s['price_inr']}) is {verdict} for {skin} skin: "
                             f"**{s['p_suitable']:.0%}** predicted preference match"
                             + (f" · confidence: **{s['confidence']}**" if s.get("confidence") else "")
                             + (f" ({s['confidence_reasons']})" if s.get("confidence_reasons") else "") + ".")
            ex = run("explain_prediction", product=product, skin_type=skin)
            drivers = [d for d in ex.get("drivers", []) if abs(d["effect_pp"]) >= 0.5]
            if drivers:
                parts.append("**Why:** " + ", ".join(
                    f"{d['ingredient_group'].replace('_', ' ')} {'(+)' if d['effect_pp'] > 0 else '(-)'}"
                    f" ({d['effect_pp']:+.1f} pts)" for d in drivers[:3]))
            rk = run("get_reaction_risk", product=product, skin_type=skin)
            if rk.get("risk_level") not in (None, "unknown"):
                line = (f"**Reaction risk:** {rk['risk_level']} ({rk['reaction_rate_pct']}% of {skin}-skin "
                        f"reviews report reactions vs {rk['category_rate_pct']}% for similar products)")
                if rk["signalled_ingredient_groups"]:
                    line += "; flagged groups: " + ", ".join(
                        sorted({g['group'].replace('_', ' ') for g in rk['signalled_ingredient_groups']}))
                parts.append(line + ".")
                if rk["review_evidence"]:
                    parts.append(f"> “{rk['review_evidence'][0]}”")
            want_dupe = re.search(r"dupe|cheaper|alternative|similar|afford|budget|save", t) or \
                (not s.get("abstain") and s.get("p_suitable", 1) < 0.6)
            if want_dupe:
                d = run("find_dupes", product=product, skin_type=skin)
                if d.get("dupes"):
                    parts.append("**Cheaper options:** " + "; ".join(
                        f"{x['product']} (₹{x['price_inr']}, saves ₹{x['saves_inr']}, "
                        f"{x['p_suitable']:.0%} match)" for x in d["dupes"]))
                else:
                    parts.append("No cheaper close matches found within your filters.")
        elif skin and re.search(r"recommend|suggest|best|which .*(buy|use)|looking for|need a", t):
            cat = next((c for c, kw in CATEGORY_WORDS.items() if re.search(kw, t)), None)
            picks = run("top_picks", skin_type=skin, category=cat,
                        max_price_inr=self.profile.get("budget_inr"))
            if picks:
                parts.append(f"**Top picks for {skin} skin" + (f" ({cat})" if cat else "") + ":**\n" +
                             "\n".join(f"{i + 1}. {p['name']} (₹{p['price_inr']}): {p['p_suitable']:.0%} preference match"
                                       for i, p in enumerate(picks)))
            else:
                parts.append("I couldn't find confident picks within those filters; try a higher budget.")
        elif not parts and not calls:
            ev = run("search_reviews", query=message)
            if ev:
                parts.append("Here's what reviewers say:\n" + "\n".join(f"> “{e['text']}”" for e in ev[:2]))
            parts.append("Tell me a product name (in quotes works best) and your skin type for a "
                         "personalised prediction.")
        tips = climate_tips(message)
        if tips:
            parts.append("**Seasonal tip:** " + " ".join(tips))
        parts.append("_Statistical estimate from reviews, not medical advice._")
        answer = "\n\n".join(parts)
        self.history += [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
        return {"answer": answer, "tool_calls": calls, "mode": "offline"}

    def _all_products(self, message: str) -> list[str]:
        found = self.engine.find_in_text(message, 6)
        return found + [p for p in self.profile.get("routine", []) if p not in found]
