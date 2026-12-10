"""T de ETL: limpiar, validar y crear variables nuevas."""
import pandas as pd

from src.config import CATEGORICAL, NUMERIC, TARGET, get_logger

log = get_logger("transform")


def transform(df):
    """Devuelve (datos_limpios, reporte_de_calidad)."""
    df = df.copy()
    reporte = {"filas_originales": len(df)}

    # 1. Texto sin espacios sobrantes
    for col in CATEGORICAL:
        df[col] = df[col].str.strip()

    # 2. Duplicados (mismo id o mismo contenido)
    antes = len(df)
    df = df.drop_duplicates().drop_duplicates(subset="id_vivienda", keep="first")
    reporte["duplicados_eliminados"] = antes - len(df)

    # 3. Tipos correctos: lo que no se pueda convertir queda como nulo
    for col in NUMERIC + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["fecha_publicacion"] = pd.to_datetime(df["fecha_publicacion"], errors="coerce")
    reporte["nulos_encontrados"] = {k: int(v) for k, v in df.isna().sum().items() if v}

    # 4. El precio es lo que queremos predecir: no se inventa, se elimina la fila
    antes = len(df)
    df = df.dropna(subset=[TARGET])
    reporte["eliminadas_sin_precio"] = antes - len(df)

    # 5. Datos invalidos: precio y metros deben ser positivos
    antes = len(df)
    invalido = (
        (df[TARGET] <= 0)
        | (df["metros_cuadrados"] <= 0)
        | (df["habitaciones"] <= 0)
        | (df["banos"] <= 0)
        | (df["antiguedad_anios"] < 0)
        | (df["parqueos"] < 0)
    )
    df = df[~invalido]
    reporte["eliminadas_invalidas"] = antes - len(df)

    # 6. Imputar con la mediana del mismo tipo de propiedad
    reporte["valores_imputados"] = {}
    for col in NUMERIC:
        n = int(df[col].isna().sum())
        if n:
            mediana = df.groupby("tipo_propiedad")[col].transform("median")
            df[col] = df[col].fillna(mediana).fillna(df[col].median())
            reporte["valores_imputados"][col] = n

    for col in NUMERIC:
        df[col] = df[col].round().astype(int)

    # 7. Variables nuevas
    df["precio_por_m2"] = (df[TARGET] / df["metros_cuadrados"]).round(2)
    df["anio_publicacion"] = df["fecha_publicacion"].dt.year
    df["fecha_publicacion"] = df["fecha_publicacion"].dt.strftime("%Y-%m-%d")

    assert (df[TARGET] > 0).all() and (df["metros_cuadrados"] > 0).all()

    # Aviso (no se eliminan): combinaciones poco realistas
    raras = (df["metros_cuadrados"] / df["habitaciones"]) < 15
    reporte["avisos_menos_de_15m2_por_habitacion"] = int(raras.sum())

    reporte["filas_finales"] = len(df)
    log.info("Reporte de calidad: %s", reporte)
    return df.reset_index(drop=True), reporte
