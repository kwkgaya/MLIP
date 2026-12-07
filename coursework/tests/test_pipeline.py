# AI-GENERATED: written by Claude (Anthropic) for the student, not by the student.
"""Run with:  pytest -q   (the API test needs a trained model)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import config
from src.data import clean, inconsistent_temperature, load_raw, validate_schema
from src.features import FeatureBuilder, build_pipeline


@pytest.fixture(scope="module")
def sample():
    return load_raw().sample(2000, random_state=config.SEED)


def test_schema_rejects_missing_column(sample):
    with pytest.raises(ValueError, match="Missing columns"):
        validate_schema(sample.drop(columns="dwell_time"))


def test_cleaning_removes_impossible_temperatures(sample):
    assert not inconsistent_temperature(clean(sample)).any()


def test_features_have_no_missing_values(sample):
    out = FeatureBuilder().fit(sample).transform(sample)
    assert not out.isna().any().any()


def test_prediction_shape_and_range(sample):
    X, y = sample.drop(columns=config.TARGET), sample[config.TARGET]
    model = build_pipeline(LogisticRegression(max_iter=1000)).fit(X, y)
    p = model.predict_proba(X.head(7))
    assert p.shape == (7, 2)
    assert np.all((p >= 0) & (p <= 1))


def test_api_predicts_and_validates(tmp_path, monkeypatch):
    if not (config.ARTIFACT_DIR / f"incident_model_v{config.MODEL_VERSION}.joblib").exists():
        pytest.skip("train the model first: python run_pipeline.py")
    from fastapi.testclient import TestClient

    from app import main
    monkeypatch.setattr(main, "PREDICTION_LOG", tmp_path / "log.jsonl")
    client = TestClient(main.app)
    assert client.get("/health").json()["status"] == "ok"
    body = client.post("/predict", json={}).json()
    assert 0 <= body["probability"] <= 1
    assert client.post("/predict", json={"location_hour": 99}).status_code == 422
