# Trajectory: Synthetic Transit Data Processing Pipeline

Trajectory is a data engineering and feature engineering pipeline for spatiotemporal transit data. It transforms raw trip records into machine learning–ready datasets with engineered features, clustering, and categorical encodings, while adhering to privacy constraints through the use of synthetic data.

## Abstract

Real-world transit trip data often contains Personally Identifiable Information (PII), making it inaccessible for open experimentation in most corporate or academic settings. To address this, Trajectory leverages domain expertise to generate synthetic datasets—in this case, ~250,000 synthetic records—to replicate key operational characteristics without exposing sensitive details.

This ensures reproducibility, regulatory compliance, and data privacy while enabling realistic model development, benchmarking, and end-to-end pipeline testing.

## Methods

Trajectory performs the following steps:

1. Synthetic Data Generation (Python)

    - Created ~250k synthetic trip records simulating real-world temporal, spatial, and operational patterns.

    - Ensured PII-free datasets while maintaining statistical similarity to real data.

2. Data Ingestion (R → MongoDB)

    - Used R scripts to load the synthetic dataset into MongoDB collections.

    - Supports easy schema mapping and batch inserts for large synthetic datasets.

3. Preprocessing & Feature Engineering (Python)

    - Extracted temporal features (day, month, year, time-of-day, weekend flags).

    - Applied Label Encoding for categorical variables with persisted encoders.

    - Ran KMeans clustering on origin/destination coordinates.

    - Applied log transforms for skewed metrics (e.g., fares, durations).

    - Flagged outliers using quantile thresholds.

Command:

```bash
python src/preprocess.py
```

Outputs:

    - Processed Parquet file (data/preprocessed/data.parquet)

    - Encoders & clustering models under models/

    - Loaded processed dataset into MongoDB collection processed_trips


4. Training (Python)

 * Trains two RandomForestClassifier models:

    - Outlier Detection → Binary classification (outlier_flag)

    - Trip Status Prediction → Multiclass classification (trip_status_encoded)

Command:
```bash
python src/train.py
```

Outputs:

    - models/out_rf.pkl → Outlier detection model

    - models/trip_status_rf.pkl → Trip status prediction model

    - Metrics & feature importances saved under reports/

5. Validation (Python)

* Loads trained models and evaluates them on the full processed dataset.

* Computes metrics:

    - Outlier RF → Accuracy, F1, ROC AUC, LogLoss

    - Trip Status RF → Accuracy, Macro Precision/Recall/F1, ROC AUC (OvR)

* Applies thresholds from config/params.yaml:

    - Outlier RF → F1 ≥ 0.60, ROC AUC ≥ 0.75

    - Trip Status RF → Accuracy ≥ 0.65, F1 ≥ 0.60

* Fails pipeline if metrics are below thresholds.

Command:
```bash
python src/validate.py
```
Outputs:

    - Validation metrics JSONs under reports/validate/

    - Combined summary.json with pass/fail status

## Configuration

All parameters are defined in config/params.yaml:
```yaml
preprocess:
  mongo_uri_env: "MONGO_URL"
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

train:
  mongo_uri_env: "MONGO_URL"
  db: "test"
  src_collection: "processed_trips"
  out_rf: "models/out_rf.pkl"
  trip_status_rf: "models/trip_status_rf.pkl"

validate:
  outlier_rf:
    f1_macro: {min: 0.60}
    roc_auc: {min: 0.75}
  trip_status_rf:
    accuracy: {min: 0.65}
    f1_macro: {min: 0.60}
```

## Environment Setup

* Python ≥ 3.10

* Install dependencies:
```bash
python -m pip install -r requirements.txt
```

* Define MongoDB connection in .env:
```bash
MONGO_URL=mongodb+srv://user:password@host/dbname
```

## DVC Integration

To run the full pipeline with DVC:
```bash
dvc repro
```

***Stages:***

1- preprocess → Data prep, encoding, clustering

2- train → Model training & metrics export

3- validate → Post-training evaluation & quality gates

Artifacts and metrics are versioned automatically for reproducibility.

## Project By

Trajectory was developed by Mohamed Gad as part of a research and engineering initiative to build reproducible, privacy-preserving pipelines for spatiotemporal taxi data.

***Website:*** mohamedgad.com

***GitHub:*** OldAlexhub

## License

This project is licensed under the MIT License.
```sql
MIT License

Copyright (c) 2025 Mohamed Gad

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

```
