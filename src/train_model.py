"""Entrena, compara y guarda los modelos de regresion."""
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.config import (CATEGORICAL, CLEAN_CSV, FEATURES, METRICS_PATH,
                        MODEL_PATH, NUMERIC, TARGET, get_logger)

log = get_logger("train_model")


def crear_pipeline(nombre):
    """Preparacion de datos + modelo en un solo objeto."""
    categoricas = ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    if nombre == "Regresion Lineal":
        # El precio crece en proporcion (m2 x zona): se trabaja en logaritmos.
        # Asi el modelo nunca puede devolver un precio negativo.
        otras = [c for c in NUMERIC if c != "metros_cuadrados"]
        prep = ColumnTransformer([
            categoricas,
            ("log_metros", FunctionTransformer(np.log), ["metros_cuadrados"]),
            ("numericas", "passthrough", otras),
        ])
        modelo = TransformedTargetRegressor(LinearRegression(), func=np.log, inverse_func=np.exp)
    else:
        prep = ColumnTransformer([categoricas, ("numericas", "passthrough", NUMERIC)])
        modelo = RandomForestRegressor(n_estimators=300, random_state=42)
    return Pipeline([("preparacion", prep), ("modelo", modelo)])


def train():
    df = pd.read_csv(CLEAN_CSV)
    # precio_por_m2 NO se usa: se calcula con el precio y seria hacer trampa
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    resultados, entrenados = {}, {}
    for nombre in ("Regresion Lineal", "Random Forest"):
        pipe = crear_pipeline(nombre).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        c = cross_validate(crear_pipeline(nombre), X_train, y_train, cv=cv,
                           scoring=("neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"))
        resultados[nombre] = {
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": float(r2_score(y_test, pred)),
            "MAE_cv": float(-c["test_neg_mean_absolute_error"].mean()),
            "RMSE_cv": float(-c["test_neg_root_mean_squared_error"].mean()),
            "R2_cv": float(c["test_r2"].mean()),
        }
        entrenados[nombre] = pipe
        log.info("%s: %s", nombre, {k: round(v, 3) for k, v in resultados[nombre].items()})

    # Se elige con validacion cruzada (menor RMSE), sin mirar los datos de prueba
    mejor = min(resultados, key=lambda n: resultados[n]["RMSE_cv"])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(entrenados[mejor], MODEL_PATH)
    salida = {"modelo_final": mejor, "filas_entrenamiento": len(X_train),
              "filas_prueba": len(X_test), "resultados": resultados}
    METRICS_PATH.write_text(json.dumps(salida, indent=2), encoding="utf-8")
    log.info("Modelo final: %s -> %s", mejor, MODEL_PATH.name)
    return salida


if __name__ == "__main__":
    train()
