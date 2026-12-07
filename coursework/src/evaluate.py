# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Held-out test metrics, diagnostic plots, importance and subgroup checks."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, accuracy_score,
                             average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit, learning_curve

from . import business, config
from .data import clean, load_raw, temporal_split


def metrics(y, p, threshold) -> dict:
    alert = p >= threshold
    return {k: round(float(v), 4) for k, v in {
        "threshold": threshold,
        "roc_auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "accuracy": accuracy_score(y, alert),
        "precision": precision_score(y, alert, zero_division=0),
        "recall": recall_score(y, alert),
        "f1": f1_score(y, alert),
        "alert_rate": alert.mean(),
        "net_benefit_gbp": business.net_benefit(y, p, threshold),
    }.items()}


def _save(name):
    plt.tight_layout()
    plt.savefig(config.FIGURE_DIR / f"{name}.png", dpi=150)
    plt.close()


def run() -> dict:
    X_train, X_test, y_train, y_test = temporal_split(clean(load_raw()))
    training = json.loads((config.RESULTS_DIR / "training.json").read_text())
    version = config.MODEL_VERSION
    final = joblib.load(config.ARTIFACT_DIR / f"incident_model_v{version}.joblib")
    models = {n: joblib.load(config.ARTIFACT_DIR / f"{n}_v{version}.joblib")
              for n in ["logistic_regression", "random_forest"]}
    threshold = training["threshold"]
    probabilities = {n: m.predict_proba(X_test)[:, 1] for n, m in models.items()}

    out = {"test": {}}
    for name, p in probabilities.items():
        # Shown at the cost-based cut-off and at the conventional 0.5.
        out["test"][name] = {"at_cost_threshold": metrics(y_test, p, threshold),
                             "at_0.5": metrics(y_test, p, 0.5)}

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for name, p in probabilities.items():
        RocCurveDisplay.from_predictions(y_test, p, name=name, ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_test, p, name=name, ax=axes[1])
    axes[0].set_title("ROC (test period)")
    axes[1].set_title("Precision-recall (test period)")
    for axis in axes:
        axis.legend(fontsize=6)
    _save("roc_pr")

    p_final = probabilities[training["chosen"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    ConfusionMatrixDisplay(confusion_matrix(y_test, p_final >= threshold),
                           display_labels=["none", "incident"]).plot(ax=axes[0],
                                                                     colorbar=False)
    axes[0].grid(False)
    axes[0].set_title(f"Confusion matrix at {threshold:.2f}")
    for name, p in probabilities.items():
        CalibrationDisplay.from_predictions(y_test, p, n_bins=10, name=name,
                                            ax=axes[1], strategy="quantile")
    axes[1].legend(fontsize=6)
    axes[1].set_title("Reliability curve")
    _save("confusion_calibration")

    # One chronological split, so the curve can grow to 80% of the training data.
    holdout = TimeSeriesSplit(n_splits=2, test_size=len(X_train) // 5, max_train_size=None)
    last_fold = [list(holdout.split(X_train))[-1]]
    sizes, train_scores, valid_scores = learning_curve(
        final, X_train, y_train, cv=last_fold,
        scoring="average_precision", train_sizes=np.linspace(0.2, 1, 5), n_jobs=4)
    plt.figure(figsize=(6, 3.4))
    plt.plot(sizes, train_scores.mean(1), marker="o", label="training")
    plt.plot(sizes, valid_scores.mean(1), marker="o", label="validation")
    plt.xlabel("training rows")
    plt.ylabel("average precision")
    plt.title("Learning curve (time-ordered CV)")
    plt.legend()
    _save("learning_curve")
    out["learning_curve"] = {"sizes": sizes.tolist(),
                             "train": train_scores.mean(1).round(4).tolist(),
                             "valid": valid_scores.mean(1).round(4).tolist()}

    importance = permutation_importance(
        final, X_test, y_test, scoring="average_precision", n_repeats=3,
        random_state=config.SEED, n_jobs=4)
    series = pd.Series(importance.importances_mean, index=X_test.columns)
    top = series.sort_values(ascending=False).head(10)
    top[::-1].plot.barh(figsize=(6, 3.6), title="Permutation importance (test)")
    plt.xlabel("drop in average precision")
    _save("importance")
    out["importance"] = top.round(4).to_dict()

    groups = []
    for station, index in X_test.groupby("location").indices.items():
        y, p = y_test.iloc[index], p_final[index]
        groups.append({"station": station, "rows": len(index),
                       "incident_rate": round(float(y.mean()), 3),
                       "alert_rate": round(float((p >= threshold).mean()), 3),
                       "recall": round(float(recall_score(y, p >= threshold)), 3),
                       "precision": round(float(precision_score(
                           y, p >= threshold, zero_division=0)), 3),
                       "roc_auc": round(float(roc_auc_score(y, p)), 3)})
    out["stations"] = sorted(groups, key=lambda g: g["recall"])

    gain, loss = business.values()
    original = (config.MINUTES_PER_INCIDENT, config.INTERVENTION_EFFECT)
    sensitivity = []
    for minutes in (5, 10, 20):
        for effect in (0.25, 0.5, 0.75):
            config.MINUTES_PER_INCIDENT, config.INTERVENTION_EFFECT = minutes, effect
            t = min(business.break_even_threshold(), 1.0)
            sensitivity.append({"minutes": minutes, "effect": effect,
                                "threshold": round(t, 3),
                                "net_gbp": business.net_benefit(y_test, p_final, t)})
    config.MINUTES_PER_INCIDENT, config.INTERVENTION_EFFECT = original
    out["sensitivity"] = sensitivity
    out["act_on_everything_gbp"] = business.net_benefit(y_test, p_final, 0.0)

    (config.RESULTS_DIR / "evaluation.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
