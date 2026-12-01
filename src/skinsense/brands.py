"""Where a brand comes from: Indian brands, Korean (K-beauty) brands, or international brands sold in India."""
from __future__ import annotations

import re

INDIAN_BRANDS = [
    "Foxtale", "Minimalist", "Plum", "Mamaearth", "Dot & Key", "Dot and Key", "The Derma Co", "Derma Co", "Deconstruct",
    "Re'equil", "Reequil", "Pilgrim", "WOW Skin Science", "WOW", "Biotique", "Himalaya", "Himalaya Herbals", "Lakme",
    "DERMDOC", "Good Vibes", "Alps Goodness", "Bella Vita", "mCaffeine", "Aqualogica", "Kama Ayurveda",
    "Forest Essentials", "Just Herbs", "Lotus Herbals", "Lotus", "Lotus Professional", "VLCC", "Joy", "Khadi Natural",
    "Khadi", "Earth Rhythm", "Dr. Sheth's", "Dr Sheth's", "Dr. Sheths", "The Conscious Chemist", "Conscious Chemist",
    "Fixderma", "Neemli Naturals", "Neemli", "Chemist at Play", "Suganda", "Quench Botanics", "Quench", "Hyphen",
    "Swiss Beauty", "Lacto Calamine", "St. Botanica", "St.Botanica", "Arata", "Juicy Chemistry", "Brillare", "Sanfe",
    "Skinkraft", "Bare Anatomy", "Be Bodywise", "Man Matters", "Beardo", "Ustraa", "Bombay Shaving Company", "Kaya",
    "Coco Soul", "Organic Harvest", "Soulflower", "Iba", "Blue Heaven", "Insight", "Faces Canada", "Sugar",
    "Sugar Cosmetics", "Kay Beauty", "Nykaa", "Nykaa Cosmetics", "Nykaa Skinrx", "Nykaa Naturals", "Kiro",
    "Vaadi Herbals", "Patanjali", "Dabur", "Jovees", "Shahnaz Husain", "Oriental Botanics", "Tvakh", "Kronokare",
    "Clinikally", "Sebamed India", "Uriage India", "Dr. Rashel", "Ayuga", "Inatur", "Moha", "Nat Habit", "Vilvah",
    "Bodywise", "The Moms Co", "The Mom's Co", "Mother Sparsh", "Mama Earth", "Ponds Men", "Fiama", "Vicco",
    "Boroplus", "Emami", "Fair & Lovely", "Glow & Lovely", "Himalaya Wellness", "Aroma Magic", "Ras Luxury Oils",
    "Kimirica", "Sukin India", "Raw Beauty Wellness", "Pinq Beauty", "Clensta", "Qraa", "Cos-IQ", "Cosiq", "Ensa",
    "Pure Sense", "Love Earth", "Myglamm", "MyGlamm", "Renee", "Hyugalife", "Fixderma", "Ipca", "Glenmark",
    "Cipla", "Acne-UV", "Sun Pharma", "Sunscoop", "Suncros", "Episoft", "Sebamed", "Dermatica India",
]
KOREAN_BRANDS = [
    "COSRX", "Innisfree", "Laneige", "Some By Mi", "SOME BY MI", "Beauty of Joseon", "Klairs", "Dear Klairs",
    "Etude", "Etude House", "Missha", "Isntree", "Round Lab", "Anua", "Skin1004", "SKIN1004", "Torriden", "Purito",
    "Benton", "Dr. Jart+", "Dr.Jart+", "Sulwhasoo", "Neogen", "Mediheal", "Banila Co", "Heimish", "iUNIK", "Pyunkang Yul",
    "Axis-Y", "Haruharu Wonder", "Mixsoon", "Abib", "Holika Holika", "The Face Shop", "TONYMOLY", "Tonymoly",
    "Nature Republic", "Mizon", "Huxley", "ma:nyo", "Manyo", "Aestura", "Illiyoon", "Goodal", "Numbuzin", "By Wishtrend",
    "Hada Labo Korea", "Medicube", "Ma:nyo", "Dr. Ceuracle", "Skinfood", "It's Skin", "Its Skin", "A'pieu", "Apieu",
    "Make P:rem", "Make Prem", "Belif", "Hera", "Sioris", "Rovectin", "Cos De Baha", "Celimax", "Tirtir", "Dr.G",
    "Dr. G", "VT Cosmetics", "VT", "Jumiso", "Beplain", "Ample:N",
    "Elizavecca", "Secret Key", "Esthetic House", "Frudia", "Thank You Farmer", "Hanyul", "Kaine",
    "Biodance", "Arencia", "Haruharu", "I'm From", "Im From", "Cosrx India", "Innisfree India", "Lagom", "Pyunkang",
    "Dr.Althea", "Dr. Althea", "hince", "Muzigae Mansion", "Rom&nd", "Romand", "Clio", "Peripera", "3CE", "Espoir",
    "Amuse", "Wakemake", "Moonshot", "Dalba", "d'Alba", "Mary&May", "Mary & May", "Nacific", "Skin&Lab", "Dr. Different",
]


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower().replace("&", "and"))


_IN = {_key(b) for b in INDIAN_BRANDS}
_KR = {_key(b) for b in KOREAN_BRANDS}


def origin_of(brand: str, sold_in_india: bool = False) -> str | None:
    """'India' for Indian brands, 'Korea' for Korean brands, 'International' for other brands sold in India
    (if sold_in_india), else None (the Sephora catalogue)."""
    k = _key(brand)
    if not k:
        return None
    if k in _KR or any(k.startswith(x) for x in _KR if len(x) >= 5):
        return "Korea"
    if k in _IN or any(k.startswith(x) for x in _IN if len(x) >= 6):
        return "India"
    return "International" if sold_in_india else None


ORIGIN_LABELS = {"India": "Indian brands", "Korea": "Korean brands (K-beauty)",
                 "International": "International brands sold in India"}
