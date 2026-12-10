"""Pruebas automaticas. Ejecutar primero: python main.py  y luego: python -m pytest"""
import json

import pandas as pd
import pytest

from src.app import app
from src.config import BASE
from src.extract import extract
from src.transform import transform

EJEMPLO = json.loads((BASE / "ejemplo.json").read_text())


@pytest.fixture
def cliente():
    return app.test_client()


def test_limpieza():
    df, reporte = transform(extract())
    assert reporte["duplicados_eliminados"] == 1
    assert len(df) == 279
    assert df.isna().sum().sum() == 0
    assert df["id_vivienda"].is_unique
    assert (df["precio_dop"] > 0).all() and (df["metros_cuadrados"] > 0).all()
    assert "precio_por_m2" in df


def test_elimina_valores_no_positivos():
    crudo = extract()
    crudo.loc[0, "precio_dop"] = -5
    crudo.loc[1, "metros_cuadrados"] = 0
    _, reporte = transform(crudo)
    assert reporte["eliminadas_invalidas"] == 2


def test_health(cliente):
    assert cliente.get("/health").get_json()["status"] == "ok"


def test_predict(cliente):
    r = cliente.post("/predict", json=EJEMPLO)
    assert r.status_code == 200
    assert r.get_json()["precio_estimado"] > 0


@pytest.mark.parametrize("cambio", [{"metros_cuadrados": -1}, {"zona": "Marte"}, {"banos": "dos"}])
def test_predict_rechaza_datos_malos(cliente, cambio):
    assert cliente.post("/predict", json={**EJEMPLO, **cambio}).status_code == 400


def test_predict_sin_json(cliente):
    assert cliente.post("/predict", data="hola").status_code == 400


def test_summary_y_pagina(cliente):
    assert cliente.get("/summary").get_json()["general"]["total_viviendas"] == 279
    assert cliente.get("/").status_code == 200
