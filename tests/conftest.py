from pathlib import Path

import pytest

from churn.train import main as train_main


@pytest.fixture(scope="session", autouse=True)
def ensure_model_exists():
    """Train once if no saved model exists, so API tests can run in any order."""
    if not Path("models/churn_model.joblib").exists():
        train_main("config.yaml")
