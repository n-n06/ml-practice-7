# Practice 7 - Credit Card Fraud Batch Prediction Pipeline

An end-to-end ML batch prediction pipeline for credit card fraud detection, orchestrated with **Apache Airflow**, backed by **PostgreSQL** and versioned with **MLflow**.

The pipeline trains an XGBoost fraud classifier, registers it to the MLflow Model Registry, and periodically scores batches of incoming transactions — simulating a real-world production ML system.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         Airflow DAG                              │
│                                                                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌────┐  │
│  │ create_  │─ │ seed_raw │─ │ release_ │─ │ predict_ │─ │... │  │
│  │ tables   │  │ _data    │  │ batch    │  │ and_     │  │    │  │
│  │          │  │          │  │          │  │ write    │  │    │  │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘  └────┘  │
└──────────────────────────────────────────────────────────────────┘
       │             │              │              │
       ▼             ▼              ▼              ▼
┌────────────────────────────────────────────────────────────────┐
│                        PostgreSQL                              │
│    ┌──────────┐      ┌──────────┐      ┌──────────────┐        │
│    │ raw_data │───── │input_data│───── │ predictions  │        │
│    └──────────┘      └──────────┘      └──────────────┘        │
└────────────────────────────────────────────────────────────────┘
                                                ▲
                                                │
                                ┌───────────────┴───────────────┐
                                │      MLflow Registry          │
                                │  credit-card-fraud-model      │
                                │        @production            │
                                └───────────────────────────────┘
```

### Component Breakdown

| Service | Purpose |
|---------|---------|
| **postgres** | Shared database hosting three schemas: `pipeline` (app data), `mlflow` (experiment tracking), `airflow` (metadata) |
| **mlflow** | Experiment tracking + model registry, backed by PostgreSQL |
| **trainer** | One-shot service that trains the XGBoost model, tunes threshold, registers it to MLflow, and saves a test set to a shared volume |
| **airflow-init** | Bootstraps Airflow DB + creates admin user |
| **airflow-webserver** | Airflow UI at `localhost:8080` |
| **airflow-scheduler** | Executes the batch prediction DAG every 5 minutes |

---

## Project Structure

```
.
├── airflow/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── dags/
│   │   └── fraud_batch_dag.py          # the batch prediction DAG
│   └── sql/                             # SQL templates used by PostgresOperator
│       ├── create_raw_table.sql
│       ├── create_input_table.sql
│       ├── create_predictions_table.sql
│       └── release_batch.sql
├── sql/
│   └── init.sql                         # creates mlflow + airflow databases on first boot
├── src/
│   └── model/
│       ├── train.py                     # training entrypoint
│       ├── preprocess.py                # pipeline / outlier helpers
│       └── mlflow_utils.py              # @mlflow_run decorator
├── docker-compose.yml
├── Dockerfile                           # trainer service image
├── pyproject.toml                       # uv-managed deps (trainer)
├── .env.example
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
- [Docker](https://docs.docker.com/get-docker/) + Docker Compose
- [Kaggle API credentials](https://www.kaggle.com/settings) (to download the dataset)

### Setup

```bash
# 1. Clone
git clone <your-repo-url>
cd <repo-name>

# 2. Configure environment
cp .env.example .env
# → edit .env if you want to change ports or credentials

# 3. Prepare folders (avoids permission issues)
mkdir -p mlruns airflow/logs
chmod 777 airflow/logs

# 4. Build and run
docker compose up --build
```

First run takes ~5–10 minutes:
1. Postgres starts, creates databases
2. MLflow installs the Postgres driver and boots up
3. Trainer downloads the dataset, trains XGBoost, registers the model
4. Airflow bootstraps and starts the scheduler

### Access the UIs

| Service | URL | Credentials |
|---------|-----|-------------|
| Airflow | http://localhost:8080 | `admin` / `admin` |
| MLflow  | http://localhost:5000 | — |

The **`fraud_batch_prediction`** DAG will trigger automatically every 5 minutes, or you can run it manually.

---

## ML Model

### Dataset
The **[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)** dataset from UCI/ULB — 284,807 transactions with only **492 fraud cases** (~0.17% positive class).

Features are PCA-transformed (`V1`–`V28`) plus `Amount`. The original `Time` column is dropped.

### Model
- **Algorithm:** XGBoost with `scale_pos_weight` for class balance
- **Hyperparameter tuning:** 5-fold stratified CV over `max_depth`, `learning_rate`, `n_estimators`, optimized for **PR-AUC** (not ROC-AUC, which is misleading on imbalanced data)
- **Threshold tuning:** optimal F1 threshold selected on a held-out validation set
- **Three-way split:** 60% train / 20% validation (threshold tuning) / 20% test (final evaluation)

### Expected Performance

```
              precision    recall  f1-score   support
          No       1.00      1.00      1.00     56533
         Yes       0.89      0.81      0.85        93
    ROC-AUC : 0.9591
    PR-AUC  : 0.8060
```

### MLflow Integration

Training logic is decorated with `@mlflow_run` (in `src/model/mlflow_utils.py`). The decorator handles:
- Starting the run
- Logging params + metrics
- Inferring and logging the model signature
- Registering the model
- Promoting the new version to the `@production` alias

The API loads the model by alias — so retraining + re-registering auto-promotes the new model without code changes.

---

## Batch Pipeline Logic

### The `fraud_batch_prediction` DAG

Runs every 5 minutes:

1. **`create_raw_table` / `create_input_table` / `create_predictions_table`**  
   Idempotent DDL (`CREATE TABLE IF NOT EXISTS`) — runs cheaply on every schedule.

2. **`seed_raw_data`**  
   On the first run, loads `test.csv` (~57k rows) from a shared volume into `raw_data`. Subsequent runs are a no-op.

3. **`release_batch`**  
   Moves 500 unreleased rows from `raw_data` → `input_data`, simulating new transaction arrivals. Uses `FOR UPDATE SKIP LOCKED` for safe concurrency.

4. **`predict_and_write`**  
   - Loads the `@production` model from MLflow
   - Loads the decision threshold from the run's MLflow params
   - Queries rows in `input_data` without predictions (via LEFT JOIN)
   - Runs inference and writes results to the `predictions` table

### Why This Design?

- **Simulates production:** the model scores *unseen* data (test set), not training data
- **Incremental release:** demonstrates a realistic pipeline that keeps processing work over time
- **Idempotent:** tasks can be re-run without duplicating rows (flag-based tracking + LEFT JOIN deduping)
- **Decoupled:** trainer and predictor communicate only via MLflow Registry + shared CSV — a realistic MLOps pattern

---

## 🔍 Inspecting Results

```bash
# Count progress
docker compose exec postgres psql -U pipeline -d pipeline -c "
  SELECT 'raw'        AS stage, COUNT(*) FROM raw_data UNION ALL
  SELECT 'released'   AS stage, COUNT(*) FROM raw_data WHERE released UNION ALL
  SELECT 'input'      AS stage, COUNT(*) FROM input_data UNION ALL
  SELECT 'predicted'  AS stage, COUNT(*) FROM predictions;
"

# See fraud distribution
docker compose exec postgres psql -U pipeline -d pipeline -c "
  SELECT prediction, COUNT(*) FROM predictions GROUP BY prediction;
"

# View recent predictions
docker compose exec postgres psql -U pipeline -d pipeline -c "
  SELECT id, input_id, prediction, probability, prediction_timestamp
  FROM predictions ORDER BY id DESC LIMIT 10;
"
```

---

## ⚙️ Configuration

### Environment Variables (`.env`)

```env
# Postgres
POSTGRES_USER=pipeline
POSTGRES_PASSWORD=pipeline
POSTGRES_DB=pipeline
POSTGRES_PORT=5432

# MLflow
MLFLOW_PORT=5000
MLFLOW_DB=mlflow
MLFLOW_TRACKING_URI=http://mlflow:5000

# Airflow
AIRFLOW_PORT=8080
AIRFLOW_USER=admin
AIRFLOW_PASSWORD=admin
AIRFLOW_UID=50000

# Pipeline
TEST_SET_PATH=/shared/test.csv
BATCH_SIZE=500
```

Adjust `BATCH_SIZE` to control how many rows are released per DAG run.


---

## Development

Run training locally (without Docker):
```bash
uv sync
export MLFLOW_TRACKING_URI=http://localhost:5000
export TEST_SET_PATH=./shared/test.csv
uv run python -m src.model.train
```

---

## Task Coverage

This project satisfies the full **Batch Prediction Pipeline** assignment:

- Reads input data from a database (`input_data`)
- Runs a trained ML model on this data (XGBoost from MLflow Registry)
- Stores prediction results back into the database (`predictions`)
- Executes automatically on a schedule (every 5 minutes via Airflow)
- PostgreSQL used throughout
- Airflow orchestration with tracked task dependencies
- Idempotent task design (safe to retry)
- MLflow integration for model versioning

---

## Tech Stack

- **Orchestration:** Apache Airflow 2.10
- **ML:** XGBoost, scikit-learn, imbalanced-learn
- **Experiment Tracking:** MLflow 2.17
- **Database:** PostgreSQL 16
- **Containerization:** Docker + Docker Compose
- **Package management:** uv
