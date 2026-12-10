"""Rutas y constantes compartidas por todo el proyecto."""
import logging
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW_CSV = BASE / "data" / "viviendas_proyecto_ciencia_datos.csv"
CLEAN_CSV = BASE / "data" / "viviendas_limpio.csv"
DB_PATH = BASE / "data" / "viviendas.db"
TABLE = "viviendas_procesadas"
MODEL_PATH = BASE / "models" / "modelo_viviendas.pkl"
METRICS_PATH = BASE / "models" / "metricas.json"
VIS_DIR = BASE / "visualizations"
LOG_FILE = BASE / "logs" / "pipeline.log"

NUMERIC = ["habitaciones", "banos", "metros_cuadrados", "antiguedad_anios", "parqueos"]
CATEGORICAL = ["zona", "tipo_propiedad", "estado_propiedad"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "precio_dop"


def get_logger(name):
    """Logger que escribe en consola y en logs/pipeline.log."""
    LOG_FILE.parent.mkdir(exist_ok=True)
    logger = logging.getLogger(name)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        for h in (logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()):
            h.setFormatter(fmt)
            logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger
