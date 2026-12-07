# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Simulated production monitoring: feature drift (PSI) and monthly performance.

Each held-out month is treated as a new batch arriving after deployment. A
second, artificially shifted batch shows that the alarm fires.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, recall_score

from . import config
from .data import MONTHS, clean, load_raw, period, temporal_split

FEATURES = ["on_train_forecast", "off_train_forecast", "dwell_time",
            "feels_like", "wind_speed", "humidity"]
PSI_ALERT = 0.2           # common rule of thumb for a significant shift
RECALL_DROP_ALERT = 0.10  # absolute fall against the first batch


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index using the reference quantiles as bins."""
    edges = np.unique(np.nanquantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference.dropna(), edges)[0] / reference.notna().sum()
    actual = np.histogram(current.dropna(), edges)[0] / current.notna().sum()
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(((actual - expected) * np.log(actual / expected)).sum())


def run() -> dict:
    X_train, X_test, _, y_test = temporal_split(clean(load_raw()))
    model = joblib.load(config.ARTIFACT_DIR
                        / f"incident_model_v{config.MODEL_VERSION}.joblib")
    meta = json.loads((config.ARTIFACT_DIR
                       / f"incident_model_v{config.MODEL_VERSION}.json").read_text())
    batches = [(f"{MONTHS[p % 12][:3]} {p // 12}", X_test[period(X_test) == p])
               for p in sorted(period(X_test).unique())]
    shifted = batches[-1][1].copy()
    shifted["on_train_forecast"] *= 2.5   # e.g. a major event or timetable change
    shifted["off_train_forecast"] *= 2.5
    batches.append(("simulated surge", shifted))

    report, baseline_recall = [], None
    for name, X in batches:
        y = y_test.loc[X.index]
        p = model.predict_proba(X)[:, 1]
        recall = recall_score(y, p >= meta["threshold"])
        baseline_recall = recall if baseline_recall is None else baseline_recall
        # Compare with the same calendar months of earlier data, otherwise
        # ordinary summer weather looks like drift against a full year.
        season = X_train[X_train["month"].isin(X["month"].unique())]
        drift = {f: round(psi(season[f], X[f]), 3) for f in FEATURES}
        alerts = [f"drift:{f}" for f, v in drift.items() if v > PSI_ALERT]
        if baseline_recall - recall > RECALL_DROP_ALERT:
            alerts.append("recall_drop")
        report.append({"batch": name, "rows": len(X),
                       "mean_probability": round(float(p.mean()), 3),
                       # Labels of a surge are unknown, so it has no performance.
                       "actual_rate": None if "simulated" in name else round(float(y.mean()), 3),
                       "average_precision": None if "simulated" in name else round(float(average_precision_score(y, p)), 3),
                       "recall": None if "simulated" in name else round(float(recall), 3),
                       "psi": drift, "alerts": alerts})

    table = pd.DataFrame({r["batch"]: r["psi"] for r in report}).T
    table.plot.bar(figsize=(8, 3.6), title="Feature drift (PSI) per batch")
    plt.axhline(PSI_ALERT, color="red", ls="--")
    plt.legend(fontsize=6)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(config.FIGURE_DIR / "monitoring_psi.png", dpi=150)
    plt.close()
    (config.RESULTS_DIR / "monitoring.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
