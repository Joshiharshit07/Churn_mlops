"""Inference layer: load the saved model and score new customers."""
import joblib
import pandas as pd


class ChurnModel:
    def __init__(self, model_path: str):
        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.feature_cols = bundle["feature_cols"]

    def predict_proba(self, records: list[dict]) -> list[float]:
        df = pd.DataFrame(records)
        missing = set(self.feature_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required fields: {sorted(missing)}")
        return self.pipeline.predict_proba(df[self.feature_cols])[:, 1].tolist()
