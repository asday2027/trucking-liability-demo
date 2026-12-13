"""Settings shared by every part of the demo."""
import os
from pathlib import Path

try:  # optional: read a local .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DEMO_DIR = DATA_DIR / "demo"
ARTIFACTS = ROOT / "model" / "artifacts"
CARDS_DIR = ROOT / "agent_cards"

# --- LLM settings (model names follow the class decks; override in .env) ---
LIGHT_MODEL = os.getenv("LIGHT_MODEL", "gpt-6-luna")
STANDARD_MODEL = os.getenv("STANDARD_MODEL", "gpt-6-sol")
# Price per 1M tokens (input, output), from the class Economics deck.
TOKEN_PRICES = {
    "light": (float(os.getenv("LIGHT_IN_PRICE", 0.10)), float(os.getenv("LIGHT_OUT_PRICE", 0.50))),
    "standard": (float(os.getenv("STANDARD_IN_PRICE", 2.00)), float(os.getenv("STANDARD_OUT_PRICE", 10.00))),
}
HAS_KEY = bool(os.getenv("OPENAI_API_KEY"))
USE_MOCK_DEFAULT = os.getenv("USE_MOCK", "0") == "1" or not HAS_KEY

# --- Business rules from the paper ---
FLAT_RATE_PER_MILE = 0.203      # small-fleet liability premium, 2024 (ATRI)
EXPENSE_PER_JOB = 10.00         # fixed expense load added to every quote
REVIEW_CEILING = 500.00         # any quote above this goes to a human underwriter
REVIEW_RATIO = 1.5              # ...or more than 50% above the fleet's usual lane price
QUOTE_TTL_MINUTES = 15
AVG_SPEED_MPH = 55.0
HOS_BUFFER_HOURS = 0.25         # a plan must leave this much legal driving time spare
NIGHT_START, NIGHT_END = 22, 5  # night driving window (10 PM to 5 AM)
MINOR_SURCHARGE = 0.10          # 10% surcharge on a repriced minor deviation
COMPLIANCE_TOLERANCE_MIN = 30   # departure within 30 minutes of the plan counts as compliant
MAJOR_RISK_RATIO = 1.5          # plan driven priced 50%+ above the committed plan = major violation

FEATURES = ["night_share", "rain", "hours_margin", "years_experience", "violations_3yr", "miles", "cargo"]
CARGO_TYPES = ["general", "refrigerated", "equipment", "aggregate"]
