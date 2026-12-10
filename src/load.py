"""L de ETL: guardar en CSV limpio y SQLite."""
import sqlite3
from contextlib import closing

import pandas as pd

from src.config import CLEAN_CSV, DB_PATH, TABLE, get_logger

log = get_logger("load")

CONSULTA_DEMO = f"""
SELECT zona,
       COUNT(*)                  AS cantidad,
       ROUND(AVG(precio_dop))    AS precio_promedio,
       ROUND(AVG(precio_por_m2)) AS precio_m2_promedio
FROM {TABLE}
GROUP BY zona
ORDER BY precio_m2_promedio DESC
"""


def load(df, db_path=DB_PATH, csv_path=CLEAN_CSV):
    try:
        df.to_csv(csv_path, index=False, encoding="utf-8")
        with closing(sqlite3.connect(db_path)) as con:
            df.to_sql(TABLE, con, if_exists="replace", index=False)
            con.commit()
    except (OSError, sqlite3.Error):
        log.exception("Error al guardar los datos")
        raise
    log.info("Guardadas %d filas en %s (tabla %s)", len(df), db_path.name, TABLE)


def consultar(sql=CONSULTA_DEMO, db_path=DB_PATH):
    with closing(sqlite3.connect(db_path)) as con:
        return pd.read_sql(sql, con)
