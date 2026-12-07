# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Central settings: paths, random seed, version and business assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "TNR_Data.csv"
ARTIFACT_DIR = ROOT / "artifacts"
FIGURE_DIR = ROOT / "reports" / "figures"
RESULTS_DIR = ROOT / "reports" / "results"
LOG_DIR = ROOT / "logs"

SEED = 42
MODEL_VERSION = "1.0.0"
TARGET = "is_incident"
# The final months are held out, imitating "train on the past, predict the future".
TEST_START = (2024, 6)

# ASSUMPTIONS (not in the data): only the GBP 250 per delay minute is given.
COST_PER_MINUTE = 250
MINUTES_PER_INCIDENT = 10      # average delay caused by one incident
INTERVENTION_COST = 250        # cost of acting on one alert
INTERVENTION_EFFECT = 0.5      # share of the delay an intervention prevents
