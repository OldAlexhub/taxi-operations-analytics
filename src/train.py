# src/train.py
import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss
)
import joblib
import yaml
import mlflow

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "config" / "params.yaml"


def load_cfg(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        full = yaml.safe_load(f) or {}
    cfg = full.get("train") or {}
    if not cfg:
        raise SystemExit("Missing 'train' section in params.yaml")
    return cfg


def stratified_split(X, y, test_size=0.2, random_state=42):
    try:
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    except ValueError:
        return train_test_split(X, y, test_size=test_size, random_state=random_state)


def metrics_binary(y_true, y_pred, y_proba):
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_proba is not None:
        p1 = y_proba[:, 1]
        m.update({
            "roc_auc": roc_auc_score(y_true, p1),
            "avg_precision": average_precision_score(y_true, p1),
            "log_loss": log_loss(y_true, y_proba),
        })
    return m


def metrics_multiclass(y_true, y_pred, y_proba):
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_proba is not None:
        try:
            m["roc_auc_ovr_macro"] = roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
        except ValueError:
            pass
        m["log_loss"] = log_loss(y_true, y_proba)
    return m


def enable_mlflow():
    uri = os.getenv("MLFLOW_TRACKING_URL") or os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        return False
    os.environ["MLFLOW_TRACKING_URI"] = uri
    # creds if provided
    if os.getenv("MLFLOW_TRACKING_USERNAME"):
        os.environ["MLFLOW_TRACKING_USERNAME"] = os.getenv("MLFLOW_TRACKING_USERNAME")
    if os.getenv("MLFLOW_TRACKING_PASSWORD"):
        os.environ["MLFLOW_TRACKING_PASSWORD"] = os.getenv("MLFLOW_TRACKING_PASSWORD")
    mlflow.set_tracking_uri(uri)
    return True


def save_artifacts(run_dir: Path, model, model_path: Path, feat_names, importances, metrics_dict):
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    fi = pd.DataFrame({"Feature": feat_names, "Importance": importances}).sort_values(
        "Importance", ascending=False
    )
    fi.to_csv(run_dir / "feature_importances.csv", index=False)

    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)


def log_model_safe(model, run_dir: Path, run_name: str):
    """Fallback for DagsHub servers that reject create_logged_model."""
    try:
        mlflow.sklearn.log_model(model, artifact_path="model")
    except Exception:
        alt = run_dir / "model.joblib"
        joblib.dump(model, alt)
        mlflow.log_artifact(str(alt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG), help="Path to params.yaml")
    args = ap.parse_args()

    # env and config
    load_dotenv(ROOT / ".env")
    cfg = load_cfg(Path(args.config))

    mongo_env = cfg.get("mongo_uri_env", "MONGO_URI")
    mongo_uri = os.getenv(mongo_env)
    if not mongo_uri:
        raise SystemExit(f"Environment variable {mongo_env} is not set. Checked {ROOT / '.env'}")

    db_name = cfg.get("db", "test")
    src_name = cfg.get("src_collection", "processed_trips")

    # connect and load data
    client = MongoClient(mongo_uri)
    data = pd.DataFrame(list(client[db_name][src_name].find({}, {"_id": 0})))
    if data.empty:
        print("No documents found in source collection. Exiting.")
        return

    # ---------- EXPERIMENT 1: Outlier classifier (binary) ----------
    out_cols = [
        "day", "month", "year", "Is_weekend", "time_of_day",
        "scheduledTime_fixed", "o_lat", "o_lon", "d_lat", "d_lon",
        "coords_clusters", "distance_mi", "shared_ride_encoded",
        "wheelchair_encoded", "airport_trip_encoded", "fare",
        "payment_method_encoded", "weather_severity", "outlier_flag"
    ]
    missing = [c for c in out_cols if c not in data.columns]
    if missing:
        raise SystemExit(f"Missing columns for outlier model: {missing}")

    out_df = data[out_cols].dropna()
    X = out_df.drop(columns="outlier_flag")
    y = out_df["outlier_flag"].astype(int)

    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, random_state=42)

    out_params = {
        "n_estimators": 505,
        "max_depth": 5,
        "min_samples_split": 5,
        "min_samples_leaf": 5,
        "max_features": "sqrt",
        "bootstrap": True,
        "class_weight": "balanced",
        "n_jobs": -1,
        "random_state": 42,
        "max_samples": 0.8,
        "criterion": "gini",
        "ccp_alpha": 0.0,
    }
    out_rf = RandomForestClassifier(**out_params).fit(X_train, y_train)
    y_pred = out_rf.predict(X_test)
    y_proba = out_rf.predict_proba(X_test)
    out_metrics = metrics_binary(y_test, y_pred, y_proba)

    out_model_path = ROOT / cfg.get("out_rf", "models/out_rf.pkl")
    out_run_dir = ROOT / "reports" / "outlier_rf"
    save_artifacts(out_run_dir, out_rf, out_model_path, out_rf.feature_names_in_, out_rf.feature_importances_, out_metrics)

    if enable_mlflow():
        with mlflow.start_run(run_name="outlier_rf"):
            mlflow.log_params(out_params)
            mlflow.log_metrics(out_metrics)
            mlflow.log_artifact(str(out_run_dir / "feature_importances.csv"))
            mlflow.log_artifact(str(out_run_dir / "metrics.json"))
            log_model_safe(out_rf, out_run_dir, "outlier_rf")

    # ---------- EXPERIMENT 2: Trip status classifier (multiclass) ----------
    status_cols = [
        "day", "month", "year", "Is_weekend", "time_of_day",
        "scheduledTime_fixed", "o_lat", "o_lon", "d_lat", "d_lon",
        "coords_clusters", "shared_ride_encoded", "wheelchair_encoded",
        "airport_trip_encoded", "payment_method_encoded", "weather_severity",
        "trip_status_encoded"
    ]
    missing = [c for c in status_cols if c not in data.columns]
    if missing:
        raise SystemExit(f"Missing columns for trip_status model: {missing}")

    status_df = data[status_cols].dropna()
    X = status_df.drop(columns="trip_status_encoded")
    y = status_df["trip_status_encoded"].astype(int)

    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, random_state=42)

    status_params = {
        "n_estimators": 505,
        "max_depth": None,
        "min_samples_split": 10,
        "min_samples_leaf": 2,
        "max_features": "sqrt",
        "bootstrap": True,
        "oob_score": True,
        "class_weight": "balanced_subsample",
        "criterion": "gini",
        "n_jobs": -1,
        "random_state": 42,
    }
    trip_status_rf = RandomForestClassifier(**status_params).fit(X_train, y_train)
    y_pred = trip_status_rf.predict(X_test)
    y_proba = trip_status_rf.predict_proba(X_test)
    status_metrics = metrics_multiclass(y_test, y_pred, y_proba)

    status_model_path = ROOT / cfg.get("trip_status_rf", "models/trip_status_rf.pkl")
    status_run_dir = ROOT / "reports" / "trip_status_rf"
    save_artifacts(status_run_dir, trip_status_rf, status_model_path,
                   trip_status_rf.feature_names_in_, trip_status_rf.feature_importances_, status_metrics)

    if enable_mlflow():
        with mlflow.start_run(run_name="trip_status_rf"):
            mlflow.log_params(status_params)
            mlflow.log_metrics(status_metrics)
            mlflow.log_artifact(str(status_run_dir / "feature_importances.csv"))
            mlflow.log_artifact(str(status_run_dir / "metrics.json"))
            log_model_safe(trip_status_rf, status_run_dir, "trip_status_rf")

    print("Saved:")
    print(f"  Outlier RF -> {out_model_path}")
    print(f"  Trip status RF -> {status_model_path}")


if __name__ == "__main__":
    main()
