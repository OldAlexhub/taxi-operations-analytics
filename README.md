# Trajectory: Synthetic Transit Data Processing Pipeline

Trajectory is a data engineering and feature engineering pipeline for spatiotemporal transit data. It transforms raw trip records into machine learning–ready datasets with engineered features, clustering, and categorical encodings, while adhering to privacy constraints through the use of synthetic data.

## Abstract

Real-world transit trip data often contains Personally Identifiable Information (PII), making it inaccessible for open experimentation in most corporate or academic settings. To address this, Trajectory leverages domain expertise to generate synthetic datasets—in this case, ~250,000 synthetic records—to replicate key operational characteristics without exposing sensitive details.

This ensures reproducibility, regulatory compliance, and data privacy while enabling realistic model development, benchmarking, and end-to-end pipeline testing.

## Methods

Trajectory performs the following steps:

1- Synthetic Data Generation (Python)

    - Created ~250k synthetic trip records simulating real-world temporal, spatial, and operational patterns.

    - Ensured PII-free datasets while maintaining statistical similarity to real data.

2- Data Ingestion (R → MongoDB)

    - Used R scripts to load the synthetic dataset into MongoDB collections.

    - Supports easy schema mapping and batch inserts for large synthetic datasets.

3- Feature Engineering (Python)

    - Extracted temporal features (day, month, year, time-of-day, weekend flags).

    - Applied Label Encoding for categorical variables with persisted encoders.

    - Ran KMeans clustering on origin/destination coordinates.

    - Applied log transforms for skewed metrics (e.g., fares, durations).

    - Marked outliers using quantile thresholds for robust downstream modeling.

4- Data Output

    - Saved processed datasets as Parquet files for ML pipelines.

## Configuration

All parameters are defined in config/params.yaml:

```yaml
preprocess:
  mongo_uri_env: "MONGO_URI"
  db: "test"
  src_collection: "trips"
  dst_collection: "processed_trips"
  output_parquet: "data/preprocessed/data.parquet"
  service_le: "models/service_le.pkl"
  kmeans_coords: "models/kmeans_coords.pkl"
  shared_le: "models/shared_le.pkl"
  wheelchair_le: "models/wheelchair_le.pkl"
  airport_le: "models/airport_le.pkl"
  payment_method_le: "models/payment_method_le.pkl"
  vehicle_type_le: "models/vehicle_type_le.pkl"
  trip_status_le: "models/trip_status_le.pkl"
  clear_dst_first: false
```

## Environment Setup

- Python ≥ 3.10

- Install dependencies:
```bash
python -m pip install -r requirements.txt
```
- Define MongoDB connection in .env:
```bash
MONGO_URI=mongodb+srv://user:password@host/dbname
```