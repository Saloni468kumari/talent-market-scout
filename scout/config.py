"""Central configuration. Every threshold lives here so it can be explained and tuned."""
import os

from dotenv import load_dotenv

load_dotenv()

# --- Routing -----------------------------------------------------------------
MIN_POSTINGS = int(os.getenv("MIN_POSTINGS", "30"))  # "enough postings" threshold
MAX_BROADEN_RETRIES = 2                               # spec: at most two retries
MAX_CLARIFY_ROUNDS = 2                                # stop nagging the user after 2 rounds

# --- Fetching ----------------------------------------------------------------
MAX_MODEL_TURNS_PER_FETCH = 6    # LLM turns inside one fetch round
MAX_TOOL_CALLS_PER_FETCH = 8     # hard cap on API calls per fetch round
RESULTS_PER_PAGE = 50            # Adzuna maximum

# --- Analysis ----------------------------------------------------------------
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))
MAX_POSTINGS_ANALYSED = int(os.getenv("MAX_POSTINGS_ANALYSED", "400"))
DESC_CHARS = 600                 # Adzuna descriptions are snippets anyway

# --- Confidence thresholds (number of postings behind an insight) -------------
CONF_HIGH = 50
CONF_MEDIUM = 15

# --- Salary ------------------------------------------------------------------
HOURS_PER_YEAR = 2080
HOURLY_BELOW = 500               # an "annual" figure below this is almost surely hourly
AMBIGUOUS_BELOW = 10_000         # 500..10k: could be monthly or junk -> excluded, counted

COUNTRY_CURRENCY = {
    "us": "USD", "gb": "GBP", "in": "INR", "ca": "CAD", "au": "AUD", "sg": "SGD",
    "de": "EUR", "fr": "EUR", "nl": "EUR", "es": "EUR", "it": "EUR", "at": "EUR",
    "be": "EUR", "nz": "NZD", "pl": "PLN", "br": "BRL", "mx": "MXN", "za": "ZAR",
    "ch": "CHF",
}
# Approximate STATIC rates (units per 1 USD). Only used if the user asks for a
# different currency than the market's. Replace with a live FX source in production.
FX_PER_USD = {"USD": 1.0, "GBP": 0.79, "EUR": 0.92, "INR": 85.0, "CAD": 1.37,
              "AUD": 1.50, "SGD": 1.30, "NZD": 1.65, "CHF": 0.88}

# --- LLM ---------------------------------------------------------------------
LLM_MODEL = os.getenv("LLM_MODEL", "anthropic:claude-sonnet-4-5")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "")  # optional second provider/model
