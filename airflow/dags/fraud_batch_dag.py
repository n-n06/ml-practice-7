import os
import logging
from datetime import datetime, timedelta

import pandas as pd
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.postgres.operators.postgres import PostgresOperator
from airflow.providers.postgres.hooks.postgres import PostgresHook

log = logging.getLogger(__name__)


"""
Configurations
"""
POSTGRES_CONN_ID = "pipeline_postgres"
TEST_CSV_PATH = os.environ.get("TEST_SET_PATH", "/shared/test.csv")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 500))
MLFLOW_TRACKING_URI = os.environ["MLFLOW_TRACKING_URI"]
MODEL_NAME = "credit-card-fraud-model"
MODEL_ALIAS = "production"

FEATURE_COLS = [f"v{i}" for i in range(1, 29)] + ["amount"]
MODEL_FEATURE_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]



"""
Task 1 of rhte DAG
"""
def seed_raw_data(**context):
    """Load test.csv into raw_data - only if raw_data is empty."""
    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)
    count = hook.get_first("SELECT COUNT(*) FROM raw_data")[0]
    
    # check for existing rows
    if count > 0:
        log.info("raw_data already has %d rows — skipping seed.", count)
        return {"seeded": False, "existing_rows": count}

    if not os.path.exists(TEST_CSV_PATH):
        raise FileNotFoundError(
            f"test.csv not found at {TEST_CSV_PATH}. "
            "Has the trainer service completed successfully?"
        )

    # ingest all data from csv to the table
    df = pd.read_csv(TEST_CSV_PATH)
    df.columns = [c.lower() for c in df.columns]  # normalize col names to match db

    log.info("Seeding raw_data with %d rows from %s", len(df), TEST_CSV_PATH)

    engine = hook.get_sqlalchemy_engine()
    df.to_sql(
        "raw_data",
        engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=1000,
    )

    log.info("Seeded %d rows into raw_data", len(df))
    return {"seeded": True, "rows_inserted": len(df)}



"""
Task 5 of the DAG
"""
def predict_and_write(**context):
    """Load model from MLflow, predict on unscored rows, write results."""
    import mlflow
    from mlflow.tracking import MlflowClient

    hook = PostgresHook(postgres_conn_id=POSTGRES_CONN_ID)
    engine = hook.get_sqlalchemy_engine()

    # fetch rows without predictions
    unscored_query = """
        SELECT i.*
        FROM input_data i
        LEFT JOIN predictions p ON p.input_id = i.id
        WHERE p.id IS NULL
    """
    df = pd.read_sql(unscored_query, engine)

    if df.empty:
        log.info("No unscored rows in input_data.")
        return {"predicted": 0}
    
    # load model from mlflow
    log.info("Loading model %s@%s from MLflow...", MODEL_NAME, MODEL_ALIAS)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    model = mlflow.sklearn.load_model(model_uri)

    # get threshold from the run params
    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    run = client.get_run(mv.run_id)
    threshold = float(run.data.params["threshold"])
    log.info("Using threshold=%.4f from run %s", threshold, mv.run_id)

    # prepare features matching the schema 
    X = pd.DataFrame(
        {new: df[old] for old, new in zip(FEATURE_COLS, MODEL_FEATURE_COLS)}
    )

    log.info("Running predictions on %d rows...", len(X))
    probas = model.predict_proba(X)[:, 1]
    preds = (probas >= threshold).astype(int)

    results = pd.DataFrame({
        "input_id": df["id"].values,
        "prediction": preds,
        "probability": probas,
    })

    results.to_sql(
        "predictions",
        engine,
        if_exists="append",
        index=False,
        method="multi",
        chunksize=1000,
    )

    fraud_count = int(results["prediction"].sum())
    log.info(
        "Wrote %d predictions (%d flagged as fraud, rate=%.4f%%)",
        len(results), fraud_count, 100 * fraud_count / len(results),
    )

    return {
        "predicted": len(results),
        "flagged_fraud": fraud_count,
    }


default_args = {
    "owner": "n_n",
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}




"""
DAG creation
"""
with DAG(
    dag_id="fraud_batch_prediction",
    description="Seed raw data, release batches, run predictions, store results.",
    default_args=default_args,
    start_date=datetime(2026, 1, 1),
    schedule="*/5 * * * *",
    catchup=False, 
    template_searchpath="/opt/airflow/sql",   #sql files
    tags=["ml", "fraud", "batch"],
    max_active_runs=1
) as dag:

    create_raw_table = PostgresOperator(
        task_id="create_raw_table",
        postgres_conn_id=POSTGRES_CONN_ID,
        sql="create_raw_table.sql",
    )

    create_input_table = PostgresOperator(
        task_id="create_input_table",
        postgres_conn_id=POSTGRES_CONN_ID,
        sql="create_input_table.sql",
    )

    create_predictions_table = PostgresOperator(
        task_id="create_predictions_table",
        postgres_conn_id=POSTGRES_CONN_ID,
        sql="create_predictions_table.sql",
    )

    seed_raw = PythonOperator(
        task_id="seed_raw_data",
        python_callable=seed_raw_data,
    )

    release_batch = PostgresOperator(
        task_id="release_batch",
        postgres_conn_id=POSTGRES_CONN_ID,
        sql="release_batch.sql",
        params={"batch_size": BATCH_SIZE},
    )

    predict = PythonOperator(
        task_id="predict_and_write",
        python_callable=predict_and_write,
    )

    # dag logic
    [create_raw_table, create_input_table] >> create_predictions_table >> seed_raw >> release_batch >> predict
