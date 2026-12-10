"""DAG de Airflow: extraer -> transformar -> cargar -> entrenar.

Se copia en la carpeta dags/ de Airflow (o se apunta AIRFLOW__CORE__DAGS_FOLDER aqui).
Airflow funciona en Linux, macOS o WSL/Docker; no en Windows directamente.
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

try:  # Airflow 3
    from airflow.sdk import DAG
    from airflow.providers.standard.operators.python import PythonOperator
except ImportError:  # Airflow 2
    from airflow import DAG
    from airflow.operators.python import PythonOperator

import pandas as pd

from src.config import BASE
from src.extract import extract
from src.load import load
from src.transform import transform
from src.train_model import train

TMP_RAW = BASE / "data" / "_tmp_extraido.csv"
TMP_CLEAN = BASE / "data" / "_tmp_transformado.csv"


def tarea_extraer():
    extract().to_csv(TMP_RAW, index=False)


def tarea_transformar():
    limpio, _ = transform(pd.read_csv(TMP_RAW))
    limpio.to_csv(TMP_CLEAN, index=False)


def tarea_cargar():
    load(pd.read_csv(TMP_CLEAN))


with DAG(
    dag_id="etl_viviendas",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    tags=["viviendas"],
) as dag:
    extraer = PythonOperator(task_id="extraer", python_callable=tarea_extraer)
    transformar = PythonOperator(task_id="transformar", python_callable=tarea_transformar)
    cargar = PythonOperator(task_id="cargar", python_callable=tarea_cargar)
    entrenar = PythonOperator(task_id="entrenar_modelo", python_callable=train)

    extraer >> transformar >> cargar >> entrenar
