"""Settings shared by all steps. Day numbers follow the M5 files: d_1 is 2011-01-29."""

from pathlib import Path

DATA_DIR = Path("data")
PLAN_DIR = Path("plan")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

M5_URL = "https://zenodo.org/api/records/12636070/files/m5-forecasting-accuracy.zip/content"
M5_MD5 = "86f57416a314197f40a17cc6fc60cbb4"

# One store per state, so the three calendars (SNAP days) differ.
STORES = ("CA_1", "TX_1", "WI_1")

HORIZON = 28
# A model is refitted at each cutoff (last day it may see) and forecasts the next 28 days.
VALIDATION_CUTOFFS = (1801, 1829, 1857)
TEST_CUTOFFS = (1885, 1913)
# Between refits the same model gets fresh sales every week.
ORIGIN_STEP = 7

# Replenishment: order once a week, delivery three days later.
REVIEW_DAYS = 7
LEAD_TIME_DAYS = 3

SEED = 42
