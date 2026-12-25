"""Regressions exercised through the HTTP contract, using fictional inputs."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from food_intelligence.api import ModelStore, create_app

PAYLOAD = dict(
    recency_days=10, frequency_90d=4, monetary_90d=1500,
    avg_order_value=375, n_categories=3, tenure_days=400,
)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e400"])
@pytest.mark.parametrize("endpoint,body", [
    ("/churn/predict", '{"recency_days":10,"frequency_90d":4,"monetary_90d":%s,"avg_order_value":375,"n_categories":3,"tenure_days":400}'),
    ("/elasticity/simulate", '{"product_id":"P000","current_price":%s,"new_price":11,"current_quantity":100}'),
])
def test_invalid_nonfinite_http_body_returns_422(tmp_path, literal, endpoint, body):
    client = TestClient(create_app(tmp_path), raise_server_exceptions=False)
    response = client.post(endpoint, content=body % literal,
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "finite_number"
    assert "input" not in response.json()["detail"][0]


def test_validation_does_not_echo_rejected_values(tmp_path):
    client = TestClient(create_app(tmp_path))
    response = client.post("/churn/predict", json={**PAYLOAD, "recency_days": "fictional-private-string"})
    assert response.status_code == 422
    assert "fictional-private-string" not in response.text
    assert response.json()["detail"][0]["loc"] == ["body", "recency_days"]


@pytest.mark.parametrize("probability,risk,will_churn", [
    (0.29999, "baixo", False), (0.3, "médio", False),
    (0.49999, "médio", False), (0.5, "médio", True),
    (0.59999, "médio", True), (0.6, "alto", True),
])
def test_churn_probability_matches_classification(tmp_path, monkeypatch, probability, risk, will_churn):
    monkeypatch.setattr(ModelStore, "get", lambda *_: object())
    monkeypatch.setattr("food_intelligence.api.predict_churn_proba", lambda *_: np.array([probability]))
    response = TestClient(create_app(tmp_path)).post("/churn/predict", json=PAYLOAD)
    assert response.status_code == 200
    assert response.json() == {
        "churn_probability": probability, "risk_level": risk, "will_churn": will_churn,
    }
