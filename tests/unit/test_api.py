import joblib
import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.serving.api import app

PATIENT = {
    "age": 63,
    "sex": 1,
    "cp": 0,
    "trestbps": 145,
    "chol": 260,
    "fbs": 0,
    "restecg": 0,
    "thalach": 120,
    "exang": 1,
    "oldpeak": 2.6,
    "slope": 1,
    "ca": 2,
    "thal": 3,
}


def test_predict_returns_probabilities(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 17)), np.tile([0, 1], 30)
    scaler = StandardScaler().fit(X)
    model = LogisticRegression().fit(scaler.transform(X), y)
    (tmp_path / "models").mkdir()
    joblib.dump(model, tmp_path / "models" / "best_model.joblib")
    joblib.dump(scaler, tmp_path / "models" / "scaler.joblib")
    monkeypatch.chdir(tmp_path)

    with TestClient(app) as client:
        assert client.get("/health").json()["model_loaded"] is True
        body = client.post("/predict", json=PATIENT).json()

    assert body["prediction"] in (0, 1)
    assert abs(body["probability_disease"] + body["probability_no_disease"] - 1) < 1e-6


def test_predict_rejects_impossible_age():
    with TestClient(app) as client:
        assert client.post("/predict", json={**PATIENT, "age": 300}).status_code == 422
