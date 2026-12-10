"""API REST en Flask: /health, /predict, /summary y una pagina de prueba en /."""
import json
import math
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from src.config import (CATEGORICAL, FEATURES, METRICS_PATH, MODEL_PATH,
                        NUMERIC, TABLE, get_logger)
from src.load import consultar

log = get_logger("api")
app = Flask(__name__)
app.json.ensure_ascii = False

modelo = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
OPCIONES = {}
if modelo is not None:
    codificador = modelo.named_steps["preparacion"].named_transformers_["categoricas"]
    OPCIONES = {c: list(v) for c, v in zip(CATEGORICAL, codificador.categories_)}

# Rangos aceptados (los mismos que hay en los datos de entrenamiento)
RANGOS = {"habitaciones": (1, 5), "banos": (1, 5), "metros_cuadrados": (38, 386),
          "antiguedad_anios": (0, 35), "parqueos": (0, 3)}


def validar(datos):
    """Devuelve (fila_limpia, lista_de_errores)."""
    if not isinstance(datos, dict):
        return None, ["El cuerpo debe ser un objeto JSON"]
    errores = [f"Falta el campo '{c}'" for c in FEATURES if c not in datos]
    fila = {}
    for c in NUMERIC:
        if c not in datos:
            continue
        v, (mini, maxi) = datos[c], RANGOS[c]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            errores.append(f"'{c}' debe ser un numero")
        elif not mini <= v <= maxi:
            errores.append(f"'{c}' debe estar entre {mini} y {maxi}")
        else:
            fila[c] = v
    for c in CATEGORICAL:
        if c not in datos:
            continue
        if datos[c] not in OPCIONES[c]:
            errores.append(f"'{c}' debe ser uno de: {', '.join(OPCIONES[c])}")
        else:
            fila[c] = datos[c]
    return fila, errores


@app.get("/")
def inicio():
    return render_template("index.html", opciones=OPCIONES, rangos=RANGOS)


@app.get("/health")
def health():
    ok = modelo is not None
    return jsonify(status="ok" if ok else "error", modelo_cargado=ok), 200 if ok else 503


@app.post("/predict")
def predict():
    if modelo is None:
        return jsonify(error="Modelo no disponible. Ejecuta: python main.py"), 503
    fila, errores = validar(request.get_json(silent=True))
    if errores:
        return jsonify(errores=errores), 400
    precio = float(modelo.predict(pd.DataFrame([fila])[FEATURES])[0])
    if precio <= 0:
        return jsonify(errores=["El modelo no puede estimar esa combinacion"]), 422
    log.info("Prediccion: %s -> %.2f", fila, precio)
    return jsonify(precio_estimado=round(precio, 2), moneda="DOP")


@app.get("/summary")
def summary():
    try:
        general = consultar(f"""SELECT COUNT(*) AS total_viviendas,
            ROUND(AVG(precio_dop)) AS precio_promedio, MIN(precio_dop) AS precio_minimo,
            MAX(precio_dop) AS precio_maximo, ROUND(AVG(precio_por_m2)) AS precio_m2_promedio
            FROM {TABLE}""").to_dict("records")[0]
        por_zona = consultar().to_dict("records")
        metricas = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        log.exception("Error en /summary")
        return jsonify(error="Datos no disponibles. Ejecuta: python main.py"), 503
    return jsonify(general=general, por_zona=por_zona, modelo=metricas["modelo_final"],
                   metricas=metricas["resultados"][metricas["modelo_final"]])


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
