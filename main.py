"""Archivo principal: ejecuta el flujo completo.

    python main.py            -> ETL + graficos + modelo
    python main.py --solo-etl -> solo ETL
"""
import json
import sys

from src.config import BASE, get_logger
from src.extract import extract
from src.load import consultar, load
from src.transform import transform

log = get_logger("main")


def main():
    try:
        log.info("=== Inicio del pipeline ===")
        limpio, reporte = transform(extract())
        load(limpio)
        with open(BASE / "data" / "reporte_calidad.json", "w", encoding="utf-8") as f:
            json.dump(reporte, f, indent=2, ensure_ascii=False)
        print("\nConsulta de prueba a SQLite:")
        print(consultar().to_string(index=False))

        if "--solo-etl" not in sys.argv:
            from src.train_model import train
            from src.visualize import crear_graficos

            crear_graficos()
            train()
        log.info("=== Pipeline terminado correctamente ===")
    except Exception:
        log.exception("El pipeline fallo")
        sys.exit(1)


if __name__ == "__main__":
    main()
