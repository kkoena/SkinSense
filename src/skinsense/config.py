"""Central configuration for SkinSense."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
LOOKUPS = ROOT / "data" / "lookups"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

SEED = 42

# Data
SKIN_TYPES = ["combination", "dry", "normal", "oily"]
REVIEW_SAMPLE = 200_000          # reviews kept for modelling (fits Colab RAM)
TOP_INGREDIENTS = 300            # most frequent ingredients kept as features
MIN_INGREDIENT_PRODUCTS = 15     # ingredient must appear in >= this many products

# Columns that leak the target (derived from ratings/engagement) and must never be features
LEAKY_COLUMNS = [
    "rating", "loves_count", "reviews", "helpfulness", "total_feedback_count",
    "total_neg_feedback_count", "total_pos_feedback_count", "value_price_usd",
]

# Free / gifted product reviews (incentivized bias)
INCENTIVIZED_PATTERNS = [
    r"received (?:this|the) (?:product|item)? ?(?:for )?free",
    r"complimentary", r"gifted", r"in exchange for (?:my|an) honest review",
    r"influenster", r"free sample", r"got this for free",
]

USD_TO_INR = 84.0

# Suitability model
TEST_SIZE = 0.2                  # share of PRODUCTS held out (cold-start test)
CALIBRATION_SIZE = 0.2           # share of training products used to fit isotonic calibration
ABSTAIN_MARGIN = 0.04            # |P(not suitable) - decision threshold| < margin -> "Not enough evidence"
OOD_PERCENTILE = 97.5            # function-profile distance above this percentile -> abstain

# Cosmetovigilance
MIN_SIGNAL_REPORTS = 20          # minimum exposed reaction reports for a signal
FDR_ALPHA = 0.05
ADVERSE_REACTIONS = ["breakout", "irritation", "allergy"]
STRATIFY_COL = "tertiary_category"   # confounding-by-indication strata (e.g. 'Blemish & Acne Treatments')

# Recommender
HYBRID_WEIGHTS = (0.55, 0.30, 0.15)   # content similarity, co-liked, popularity prior
TOP_K = 10

# Chat
LLM_BASE_URL_ENV = "LLM_BASE_URL"      # e.g. https://api.groq.com/openai/v1
LLM_API_KEY_ENV = "LLM_API_KEY"
LLM_MODEL_ENV = "LLM_MODEL"            # e.g. llama-3.3-70b-versatile / gemini-2.0-flash
