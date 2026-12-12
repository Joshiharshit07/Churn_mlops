"""Training entrypoint: python -m churn.train --config config.yaml

Every run is logged to MLflow: params, metrics, config, data fingerprint, model.
"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churn.data import generate_churn_data, load_data, save_data
from churn.features import build_preprocessor


def file_hash(path: str) -> str:
    """Fingerprint of the exact data file used (links a model to its data)."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:12]


def main(config_path: str) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    fcfg, mcfg = cfg["features"], cfg["model"]

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    # 1. Data (generate if missing)
    if not Path(cfg["data"]["path"]).exists():
        save_data(generate_churn_data(cfg["data"]["n_rows"], cfg["data"]["seed"]), cfg["data"]["path"])
    df = load_data(cfg["data"]["path"])

    feature_cols = fcfg["numeric"] + fcfg["categorical"]
    X, y = df[feature_cols], df[fcfg["target"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=mcfg["test_size"], stratify=y, random_state=mcfg["params"]["random_state"]
    )

    with mlflow.start_run():
        # 2. Log what went IN
        mlflow.log_params(mcfg["params"])
        mlflow.log_param("data_hash", file_hash(cfg["data"]["path"]))
        mlflow.log_param("n_features", len(feature_cols))
        mlflow.log_artifact(config_path)

        # 3. Train: preprocessing + classifier saved together
        pipeline = Pipeline(
            [
                ("prep", build_preprocessor(fcfg["numeric"], fcfg["categorical"])),
                ("clf", GradientBoostingClassifier(**mcfg["params"])),
            ]
        )
        pipeline.fit(X_train, y_train)

        # 4. Evaluate and log what came OUT
        proba = pipeline.predict_proba(X_test)[:, 1]
        metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
            "f1_at_0.5": round(float(f1_score(y_test, proba >= 0.5)), 4),
        }
        mlflow.log_metrics(metrics)
        # We trained this model ourselves, so trusting this one tree type is safe
        mlflow.sklearn.log_model(
            pipeline, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        # 5. Local copy used by predict.py
        Path(cfg["artifacts"]["model_path"]).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": pipeline, "feature_cols": feature_cols}, cfg["artifacts"]["model_path"])
        Path(cfg["artifacts"]["metrics_path"]).write_text(json.dumps(metrics, indent=2))

    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    main(parser.parse_args().config)