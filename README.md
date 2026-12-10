# Sistema inteligente de análisis y predicción de precios de viviendas

Proyecto final de Programación IV, Ciencia de los Datos.

**Flujo:** CSV → ETL → SQLite → visualización → Machine Learning → API Flask → Docker

## Ejecutar con Docker (recomendado)

```bash
docker compose up --build
```
o sin Compose:
```bash
docker build -t viviendas-api .
docker run --rm -p 5000:5000 viviendas-api
```
Abrir http://localhost:5000

## Ejecutar sin Docker (Python 3.11 a 3.13)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac / Linux
pip install -r requirements-dev.txt
python main.py                  # ETL + gráficos + modelo
python -m pytest                # pruebas
python src/app.py               # API en http://localhost:5000
```

## API

| Ruta | Método | Descripción |
|---|---|---|
| `/` | GET | Formulario de prueba |
| `/health` | GET | Estado del servicio |
| `/predict` | POST | Devuelve `precio_estimado` |
| `/summary` | GET | Resumen de datos y métricas |

Ejemplo (en Windows usar `curl.exe`):
```bash
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d @ejemplo.json
```

## Estructura

```
data/            CSV original, CSV limpio, viviendas.db, reporte de calidad
src/             extract, transform, load, visualize, train_model, app
dags/            DAG de Airflow
notebooks/       análisis exploratorio
models/          modelo_viviendas.pkl y métricas
visualizations/  gráficos PNG y gráfico interactivo HTML
logs/            registro de ejecución
tests/           pruebas automatizadas
main.py          ejecuta todo el flujo
```

## Calidad de datos

281 filas → 1 duplicado eliminado, 1 fila sin precio eliminada (es la variable objetivo),
2 valores imputados con la mediana por tipo de propiedad → **279 filas**.

## Resultados

| Modelo | MAE (RD$) | RMSE (RD$) | R² | R² validación cruzada |
|---|---|---|---|---|
| **Regresión Lineal (logarítmica)** | 1,298,808 | 1,678,165 | 0.957 | 0.947 |
| Random Forest | 1,621,376 | 2,113,192 | 0.932 | 0.841 |

## Airflow

El archivo `dags/viviendas_dag.py` define `extraer → transformar → cargar → entrenar_modelo`.
Airflow requiere Linux, macOS o WSL:
```bash
pip install apache-airflow
export AIRFLOW__CORE__DAGS_FOLDER=$(pwd)/dags
airflow standalone
```
