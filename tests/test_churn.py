import pytest

from churn.data import generate_churn_data
from churn.predict import ChurnModel
from churn.train import main as train_main

CONFIG = "config.yaml"
MODEL = "models/churn_model.joblib"

GOOD = {
    "tenure_months": 3, "monthly_charges": 95.0, "support_calls": 4,
    "late_payments": 2, "contract_type": "month-to-month", "payment_method": "cash",
}


def test_data_schema_and_target():
    df = generate_churn_data(500, seed=1)
    assert df["churned"].isin([0, 1]).all()
    assert df.isna().sum().sum() == 0


def test_training_meets_quality_gate():
    metrics = train_main(CONFIG)
    assert metrics["roc_auc"] > 0.70  # a "quality gate": fail the build if model is bad


def test_prediction_is_valid_probability():
    p = ChurnModel(MODEL).predict_proba([GOOD])[0]
    assert 0.0 <= p <= 1.0


def test_risky_customer_scores_higher_than_loyal_one():
    loyal = {**GOOD, "tenure_months": 60, "support_calls": 0, "late_payments": 0,
             "contract_type": "two-year", "monthly_charges": 40.0}
    m = ChurnModel(MODEL)
    assert m.predict_proba([GOOD])[0] > m.predict_proba([loyal])[0]


def test_missing_field_raises_clear_error():
    bad = {k: v for k, v in GOOD.items() if k != "tenure_months"}
    with pytest.raises(ValueError, match="tenure_months"):
        ChurnModel(MODEL).predict_proba([bad])
