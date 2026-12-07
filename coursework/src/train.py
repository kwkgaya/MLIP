# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Tune two model families, select by cross-validation and save versioned models."""
import hashlib
import json
import platform
import time
from datetime import datetime

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     TimeSeriesSplit, cross_validate)

from . import business, config
from .data import clean, load_raw, temporal_split
from .features import build_pipeline

SCORING = {"average_precision": "average_precision", "roc_auc": "roc_auc",
           "brier": "neg_brier_score"}

CANDIDATES = {
    "logistic_regression": (
        LogisticRegression(max_iter=3000),
        {"model__C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10],
         "model__class_weight": [None, "balanced"]},
        12),
    "random_forest": (
        RandomForestClassifier(random_state=config.SEED, n_jobs=1),
        {"model__n_estimators": [200, 300],
         "model__max_depth": [8, 12, 16, None],
         "model__min_samples_leaf": [2, 5, 10, 20, 50],
         "model__max_features": ["sqrt", 0.2, 0.4],
         "model__class_weight": [None, "balanced_subsample"]},
        12),
}


def log_experiment(record: dict) -> None:
    """Append one experiment to logs/experiments.jsonl."""
    config.LOG_DIR.mkdir(exist_ok=True)
    record = {"time": datetime.now().isoformat(timespec="seconds"),
              "version": config.MODEL_VERSION, "seed": config.SEED, **record}
    with open(config.LOG_DIR / "experiments.jsonl", "a") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def load_model(name: str):
    """Load a tuned model; the chosen one is stored once, as the incident model."""
    meta = config.ARTIFACT_DIR / f"incident_model_v{config.MODEL_VERSION}.json"
    if name == json.loads(meta.read_text())["model"]:
        name = "incident_model"
    return joblib.load(config.ARTIFACT_DIR / f"{name}_v{config.MODEL_VERSION}.joblib")


def _scores(result, index=None) -> dict:
    """Mean and std of each metric from a search or cross_validate result."""
    out = {}
    for name in SCORING:
        if index is None:
            values = result[f"test_{name}"]
            mean, std = values.mean(), values.std()
        else:
            mean = result[f"mean_test_{name}"][index]
            std = result[f"std_test_{name}"][index]
        sign = -1 if name == "brier" else 1
        out[name] = {"mean": round(float(sign * mean), 4),
                     "std": round(float(std), 4)}
    return out


def run() -> dict:
    X_train, X_test, y_train, y_test = temporal_split(clean(load_raw()))
    # Rows are in time order, so each fold validates on later data than it trains on.
    time_cv = TimeSeriesSplit(n_splits=5)
    random_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)

    results = {"train_rows": len(X_train), "test_rows": len(X_test),
               "train_rate": float(y_train.mean()),
               "test_rate": float(y_test.mean()), "models": {}}

    baseline = cross_validate(build_pipeline(DummyClassifier(strategy="prior")),
                              X_train, y_train, cv=time_cv, scoring=SCORING)
    results["models"]["baseline"] = {"time_cv": _scores(baseline)}
    log_experiment({"model": "baseline", "time_cv": _scores(baseline)})

    tuned = {}
    for name, (model, space, n_iter) in CANDIDATES.items():
        started = time.time()
        search = RandomizedSearchCV(
            build_pipeline(model), space, n_iter=n_iter, cv=time_cv,
            scoring=SCORING, refit="average_precision",
            random_state=config.SEED, n_jobs=4)
        search.fit(X_train, y_train)
        tuned[name] = search.best_estimator_
        for i, params in enumerate(search.cv_results_["params"]):
            log_experiment({"model": name, "params": params,
                            "time_cv": _scores(search.cv_results_, i)})
        stratified = cross_validate(search.best_estimator_, X_train, y_train,
                                    cv=random_cv, scoring=SCORING, n_jobs=4)
        results["models"][name] = {
            "search_space": space, "n_iter": n_iter,
            "best_params": search.best_params_,
            "time_cv": _scores(search.cv_results_, search.best_index_),
            "stratified_cv": _scores(stratified),
            "search_seconds": round(time.time() - started, 1)}
        print(name, results["models"][name]["time_cv"], search.best_params_)

    # Selection uses cross-validation only; the test set plays no part.
    chosen = max(tuned, key=lambda n:
                 results["models"][n]["time_cv"]["average_precision"]["mean"])
    results["chosen"] = chosen
    # No extra calibration step: isotonic calibration was tried and left the
    # Brier score unchanged while making the saved model five times larger.
    final = tuned[chosen]
    results["threshold"] = business.break_even_threshold()

    config.ARTIFACT_DIR.mkdir(exist_ok=True)
    stem = f"incident_model_v{config.MODEL_VERSION}"
    joblib.dump(final, config.ARTIFACT_DIR / f"{stem}.joblib", compress=3)
    for name, estimator in tuned.items():
        if name != chosen:
            joblib.dump(estimator, config.ARTIFACT_DIR
                        / f"{name}_v{config.MODEL_VERSION}.joblib", compress=3)
    metadata = {
        "version": config.MODEL_VERSION, "model": chosen,
        "created": datetime.now().isoformat(timespec="seconds"),
        "threshold": results["threshold"],
        "params": results["models"][chosen]["best_params"],
        "data_sha256": hashlib.sha256(config.DATA_PATH.read_bytes()).hexdigest(),
        "train_rows": len(X_train), "python": platform.python_version(),
        "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
    }
    (config.ARTIFACT_DIR / f"{stem}.json").write_text(json.dumps(metadata, indent=2))
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "training.json").write_text(
        json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    run()
