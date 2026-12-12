import pytest
from fastapi.testclient import TestClient

from churn.api import app

GOOD = {
    "tenure_months": 3, "monthly_charges": 95.0, "support_calls": 4,
    "late_payments": 2, "contract_type": "month-to-month", "payment_method": "cash",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" runs startup, so the model gets loaded
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_returns_valid_probability(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["will_churn"], bool)


def test_batch_returns_one_result_per_customer(client):
    r = client.post("/predict/batch", json={"customers": [GOOD, GOOD, GOOD]})
    assert r.status_code == 200 and len(r.json()) == 3


def test_missing_field_is_rejected_with_422(client):
    bad = {k: v for k, v in GOOD.items() if k != "tenure_months"}
    assert client.post("/predict", json=bad).status_code == 422


def test_invalid_category_is_rejected_with_422(client):
    assert client.post("/predict", json={**GOOD, "contract_type": "weekly"}).status_code == 422


def test_negative_value_is_rejected_with_422(client):
    assert client.post("/predict", json={**GOOD, "monthly_charges": -5}).status_code == 422
