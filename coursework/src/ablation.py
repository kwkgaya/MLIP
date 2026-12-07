# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Does the derived feature help? Time-ordered CV with and without it."""
import json

import joblib
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from . import config
from .data import clean, load_raw, temporal_split
from .features import NUMERIC
from .train import log_experiment

CROSS = "passengers_per_dwell_min"


def run() -> dict:
    X, _, y, _ = temporal_split(clean(load_raw()))
    out = {}
    for name in ["logistic_regression", "random_forest"]:
        model = joblib.load(config.ARTIFACT_DIR / f"{name}_v{config.MODEL_VERSION}.joblib")
        for label, columns in [("with", NUMERIC),
                               ("without", [c for c in NUMERIC if c != CROSS])]:
            candidate = clone(model).set_params(
                prepare__transformers=[
                    ("num", model["prepare"].transformers[0][1], columns),
                    model["prepare"].transformers[1]])
            score = cross_val_score(candidate, X, y, cv=TimeSeriesSplit(5),
                                    scoring="average_precision", n_jobs=4)
            out[f"{name}_{label}_cross"] = round(float(score.mean()), 4)
            log_experiment({"model": name, "ablation": f"{label} {CROSS}",
                            "average_precision": out[f"{name}_{label}_cross"]})
    (config.RESULTS_DIR / "ablation.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(run())
