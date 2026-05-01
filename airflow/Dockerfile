FROM apache/airflow:2.10.3-python3.11

USER airflow

COPY --chown=airflow:airflow requirements.txt /tmp/requirements.txt

RUN pip install --no-cache-dir \
    --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-2.10.3/constraints-3.11.txt" \
    -r /tmp/requirements.txt
