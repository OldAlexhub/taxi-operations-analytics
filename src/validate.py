# src/validate.py
import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, log_loss
)
import joblib
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "config" / "params.yaml"


def load_cfg(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        full = yaml.safe_load(f) or {}
    # pull sections we need
    train_cfg = full.get("train") or {}
    preprocess_cfg = full.get("preprocess") or {}
    validate_cfg = full.get("validate") or {}
    return {"train": train_cfg, "preprocess": preprocess_cfg, "validate": validate_cfg}


def to_metrics_binary(y_true, y_pred, y_proba):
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


def to_metrics_multiclass(y_true, y_pred, y_proba):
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


def load_processed_df(mongo_uri: str, db: str, collection: str, parquet_fallback: Path | None) -> pd.DataFrame:
    # try Mongo first
    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=6000)
        data = pd.DataFrame(list(client[db][collection].find({}, {"_id": 0})))
        if not data.empty:
            return data
    except Exception:
        pass
    # fallback to parquet if provided
    if parquet_fallback and parquet_fallback.exists():
        return pd.read_parquet(parquet_fallback)
    raise SystemExit("Validation data not found in Mongo and no parquet fallback present.")


def check_thresholds(metrics_dict: dict, thresholds: dict) -> list:
    """Return list of failures; empty means pass."""
    failures = []
    for k, v in thresholds.items():
        if k not in metrics_dict:
            failures.append(f"Threshold key '{k}' not in computed metrics")
            continue
        target = v.get("min") if isinstance(v, dict) else v
        # if dict has 'max', enforce that too
        if isinstance(v, dict) and "max" in v and metrics_dict[k] > v["max"]:
            failures.append(f"{k}={metrics_dict[k]:.6f} > max {v['max']}")
        if target is not None and metrics_dict[k] < target:
            failures.append(f"{k}={metrics_dict[k]:.6f} < min {target}")
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG), help="Path to params.yaml")
    args = ap.parse_args()

    # env and config
    load_dotenv(ROOT / ".env")
    cfg = load_cfg(Path(args.config))
    tcfg, pcfg, vcfg = cfg["train"], cfg["preprocess"], cfg["validate"]

    mongo_env = tcfg.get("mongo_uri_env", "MONGO_URI")
    mongo_uri = os.getenv(mongo_env)
    if not mongo_uri:
        raise SystemExit(f"Environment variable {mongo_env} is not set. Checked {ROOT / '.env'}")

    db_name = tcfg.get("db", "test")
    src_name = tcfg.get("src_collection", "processed_trips")
    parquet_fb = ROOT / pcfg.get("output_parquet", "data/preprocessed/data.parquet")

    # load data
    df = load_processed_df(mongo_uri, db_name, src_name, parquet_fb)
    if df.empty:
        raise SystemExit("Processed dataset is empty. Validation aborted.")

    reports_dir = ROOT / "reports" / "validate"
    reports_dir.mkdir(parents=True, exist_ok=True)

    # ---------- Validate Outlier RF (binary) ----------
    out_model_path = ROOT / tcfg.get("out_rf", "models/out_rf.pkl")
    results = {}

    if out_model_path.exists():
        out_rf = joblib.load(out_model_path)
        out_cols = list(getattr(out_rf, "feature_names_in_", []))
        if not out_cols:
            raise SystemExit("Outlier model is missing feature_names_in_. Re-train with scikit-learn >=1.0.")

        missing = [c for c in out_cols if c not in df.columns]
        if missing:
            raise SystemExit(f"Validation: missing features for outlier model: {missing}")

        out_df = df.dropna(subset=out_cols + ["outlier_flag"])
        X = out_df[out_cols]
        y = out_df["outlier_flag"].astype(int)

        y_pred = out_rf.predict(X)
        y_proba = out_rf.predict_proba(X)
        out_metrics = to_metrics_binary(y, y_pred, y_proba)
        results["outlier_rf"] = out_metrics

        with open(reports_dir / "outlier_metrics.json", "w", encoding="utf-8") as f:
            json.dump(out_metrics, f, indent=2)
    else:
        print(f"[WARN] Outlier model not found at {out_model_path}; skipping.")

    # ---------- Validate Trip Status RF (multiclass) ----------
    status_model_path = ROOT / tcfg.get("trip_status_rf", "models/trip_status_rf.pkl")

    if status_model_path.exists():
        status_rf = joblib.load(status_model_path)
        s_cols = list(getattr(status_rf, "feature_names_in_", []))
        if not s_cols:
            raise SystemExit("Trip status model is missing feature_names_in_. Re-train with scikit-learn >=1.0.")

        if "trip_status_encoded" not in df.columns:
            raise SystemExit("Processed data missing 'trip_status_encoded' target required for validation.")

        missing = [c for c in s_cols if c not in df.columns]
        if missing:
            raise SystemExit(f"Validation: missing features for trip status model: {missing}")

        s_df = df.dropna(subset=s_cols + ["trip_status_encoded"])
        X = s_df[s_cols]
        y = s_df["trip_status_encoded"].astype(int)

        y_pred = status_rf.predict(X)
        # predict_proba may fail if classifier disabled probability
        try:
            y_proba = status_rf.predict_proba(X)
        except Exception:
            y_proba = None

        status_metrics = to_metrics_multiclass(y, y_pred, y_proba)
        results["trip_status_rf"] = status_metrics

        with open(reports_dir / "trip_status_metrics.json", "w", encoding="utf-8") as f:
            json.dump(status_metrics, f, indent=2)
    else:
        print(f"[WARN] Trip status model not found at {status_model_path}; skipping.")

    # ---------- Apply thresholds (optional) ----------
    # Example in params.yaml:
    # validate:
    #   outlier_rf:
    #     f1_macro: {min: 0.6}
    #     roc_auc: {min: 0.75}
    #   trip_status_rf:
    #     accuracy: {min: 0.65}
    #     f1_macro: {min: 0.6}
    failures = []
    if vcfg:
        for model_key, thresh in vcfg.items():
            if not isinstance(thresh, dict):
                continue
            if model_key not in results:
                failures.append(f"No metrics computed for '{model_key}' but thresholds provided.")
                continue
            model_failures = check_thresholds(results[model_key], thresh)
            failures.extend([f"{model_key}: {msg}" for msg in model_failures])

    # write a combined report
    with open(reports_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": results, "failures": failures}, f, indent=2)

    # console summary
    print("Validation metrics:")
    for k, v in results.items():
        print(f"  {k}: " + ", ".join([f"{mk}={mv:.4f}" for mk, mv in v.items() if isinstance(mv, (int, float, np.floating))]))
    if failures:
        print("\nVALIDATION FAILED:")
        for msg in failures:
            print(" - " + msg)
        sys.exit(1)
    else:
        print("\nValidation passed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
