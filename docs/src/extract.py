"""E de ETL: leer el CSV original."""
import pandas as pd

from src.config import FEATURES, RAW_CSV, TARGET, get_logger

log = get_logger("extract")


def extract(path=RAW_CSV):
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except FileNotFoundError:
        log.error("No se encontro el archivo %s", path)
        raise
    faltan = set(FEATURES + [TARGET, "id_vivienda", "fecha_publicacion"]) - set(df.columns)
    if faltan:
        log.error("Faltan columnas: %s", faltan)
        raise ValueError(f"Faltan columnas: {faltan}")
    log.info("Extraidas %d filas y %d columnas", *df.shape)
    return df
