# src/preprocess.py
import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import joblib
from dotenv import load_dotenv
from pymongo import MongoClient
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans

# Resolve repo root relative to this file
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = ROOT / "config" / "params.yaml"

def load_cfg(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        full = yaml.safe_load(f) or {}
    cfg = full.get("preprocess") or {}
    if not cfg:
        raise SystemExit("Missing 'preprocess' section in params.yaml")
    return cfg

def chunked(records, size=1000):
    for i in range(0, len(records), size):
        yield records[i:i + size]

def fit_encode(df: pd.DataFrame, colname: str, out_path: Path) -> str:
    if colname not in df.columns:
        raise KeyError(f"Missing column '{colname}' required for encoder at {out_path}")
    le = LabelEncoder()
    enc_col = f"{colname}_encoded"
    df[enc_col] = le.fit_transform(df[colname].astype("string"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(le, out_path)
    return enc_col

def _model_paths_from_cfg(cfg: dict) -> dict:
    """
    Support either:
      preprocess:
        models:
          service_le: models/service_le.pkl
          ...
    or flat keys:
      preprocess:
        service_le: models/service_le.pkl
        ...
    """
    models = {}
    if isinstance(cfg.get("models"), dict):
        models.update(cfg["models"])
    # Fall back to flat keys
    for k in [
        "service_le", "kmeans_coords", "shared_le", "wheelchair_le",
        "airport_le", "payment_method_le", "vehicle_type_le", "trip_status_le",
    ]:
        if k in cfg and k not in models:
            models[k] = cfg[k]
    return models

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG), help="Path to params.yaml")
    args = ap.parse_args()

    # Load .env explicitly from repo root so MONGO_URI is visible no matter cwd
    load_dotenv(ROOT / ".env")

    # Load params
    cfg = load_cfg(Path(args.config))

    mongo_env = cfg.get("mongo_uri_env", "MONGO_URI")
    mongo_uri = os.getenv(mongo_env)
    if not mongo_uri:
        raise SystemExit(f"Environment variable {mongo_env} is not set. Checked .env at {ROOT / '.env'}")

    db_name = cfg.get("db", "test")
    src_name = cfg.get("src_collection", "trips")
    dst_name = cfg.get("dst_collection", "processed_trips")

    client = MongoClient(mongo_uri)
    db = client[db_name]
    src = db[src_name]
    dst = db[dst_name]

    # Pull source data
    data = pd.DataFrame(list(src.find({}, {"_id": 0})))
    if data.empty:
        print("No documents found in source collection. Exiting.")
        return

    # Datetime normalization
    data["trip_date"] = pd.to_datetime(data.get("trip_date"), errors="coerce")
    data["day"] = data["trip_date"].dt.day
    data["month"] = data["trip_date"].dt.month
    data["year"] = data["trip_date"].dt.year

    # Weekend flag
    if "dow" in data.columns:
        data["Is_weekend"] = np.where(data["dow"].isin([5, 6]), 1, 0)
    else:
        data["Is_weekend"] = np.where(data["trip_date"].dt.dayofweek.isin([5, 6]), 1, 0)

    # Time of day bucketing
    if "hour" in data.columns and pd.api.types.is_numeric_dtype(data["hour"]):
        h = data["hour"] % 24
    else:
        h = data["trip_date"].dt.hour
    bins = [-1, 6, 12, 18, 24]   # night 0 to 5, morning 6 to 11, afternoon 12 to 17, evening 18 to 23
    labels = [4, 1, 2, 3]
    data["time_of_day"] = pd.cut(h, bins=bins, labels=labels, right=False).astype("int64")

    # Numeric hour.fraction for key timestamps
    for col, out in [
        ("scheduledTime", "scheduledTime_fixed"),
        ("driver_arrival", "driver_arrival_fixed"),
        ("dropoff_time", "dropoff_time_fixed"),
    ]:
        if col in data.columns:
            dt = pd.to_datetime(data[col], errors="coerce")
            data[out] = dt.dt.hour + (dt.dt.minute / 60.0)

    # Clamp negatives
    if "early_late_min" in data.columns:
        data["early_late_min"] = np.where(data["early_late_min"] < 0, 0, data["early_late_min"])

    # Resolve model paths
    model_cfg = _model_paths_from_cfg(cfg)
    def mpath(key: str, default_name: str) -> Path:
        p = ROOT / model_cfg.get(key, f"models/{default_name}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # Fit and persist encoders
    fit_encode(data, "service_type", mpath("service_le", "service_le.pkl"))
    fit_encode(data, "shared_ride", mpath("shared_le", "shared_le.pkl"))
    fit_encode(data, "wheelchair", mpath("wheelchair_le", "wheelchair_le.pkl"))
    fit_encode(data, "airport_trip", mpath("airport_le", "airport_le.pkl"))
    fit_encode(data, "payment_method", mpath("payment_method_le", "payment_method_le.pkl"))
    fit_encode(data, "vehicle_type", mpath("vehicle_type_le", "vehicle_type_le.pkl"))
    fit_encode(data, "trip_status", mpath("trip_status_le", "trip_status_le.pkl"))

    # KMeans on coordinates if present
    if {"o_lat", "o_lon", "d_lat", "d_lon"}.issubset(data.columns):
        addresses = data[["o_lat", "o_lon", "d_lat", "d_lon"]].to_numpy()
        kmeans = KMeans(
            n_clusters=12,
            init="k-means++",
            n_init="auto",
            max_iter=300,
            tol=1e-4,
            verbose=0,
            random_state=42,
            copy_x=True,
            algorithm="lloyd",
        )
        kmeans.fit(addresses)
        data["coords_clusters"] = kmeans.labels_.astype("int32")
        joblib.dump(kmeans, mpath("kmeans_coords", "kmeans_coords.pkl"))
    else:
        data["coords_clusters"] = np.nan

    # OTP to numeric if present
    if "on_time_pickup" in data.columns:
        data["otp"] = np.where(data["on_time_pickup"].astype("string") == "True", 1, 0)

    # Select features if present
    wanted = [
        "day", "month", "year", "Is_weekend", "time_of_day",
        "service_type_encoded",
        "scheduledTime_fixed", "driver_arrival_fixed", "dropoff_time_fixed",
        "coords_clusters", "distance_mi",
        "shared_ride_encoded", "wheelchair_encoded", "wait_min", "dwell_min",
        "duration_min", "airport_trip_encoded", "toll_amt", "fare", "tips",
        "payment_method_encoded", "vehicle_type_encoded", "early_late_min",
        "weather_severity", "trip_status_encoded", "otp",
        "fuel_gal", "fuel_cost", "co2_lb","o_lat", "o_lon", "d_lat", "d_lon",
    ]
    present = [c for c in wanted if c in data.columns]
    new = data[present].copy()

    # Log1p transforms where present
    for col in ["duration_min", "fare", "tips"]:
        if col in new.columns:
            new.loc[:, col] = np.log1p(new[col])

    # Outlier flag using available cols
    qcols = [c for c in ["distance_mi", "fare", "duration_min", "weather_severity"] if c in new.columns]
    if qcols:
        mask = np.zeros(len(new), dtype=bool)
        for c in qcols:
            q01 = new[c].quantile(0.01)
            q99 = new[c].quantile(0.99)
            mask |= (new[c] > q99) | (new[c] < q01)
        new["outlier_flag"] = mask.astype(int)
    else:
        new["outlier_flag"] = 0

    # Write parquet
    out_parquet = ROOT / cfg.get("output_parquet", "data/preprocessed/data.parquet")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(out_parquet, index=False)

    # Load into destination collection
    if cfg.get("clear_dst_first"):
        dst.delete_many({})

    records = new.replace({np.nan: None}).to_dict(orient="records")
    inserted = 0
    for batch in chunked(records, size=1000):
        res = dst.insert_many(batch, ordered=False)
        inserted += len(res.inserted_ids)

    print(f"Wrote {len(new):,} rows to {out_parquet}")
    print(f"Inserted {inserted:,} docs into {db_name}.{dst_name}")

if __name__ == "__main__":
    main()
