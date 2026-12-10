"""Genera los graficos del proyecto (colores claros segun psicologia del color)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from src.config import CLEAN_CSV, NUMERIC, TARGET, VIS_DIR, get_logger

log = get_logger("visualize")

# Azul = confianza | Verde = dinero y crecimiento | Durazno = hogar y calidez
# Lavanda = exclusividad | Gris azulado = texto sereno y legible
AZUL, VERDE, DURAZNO, LAVANDA = "#8EC5E8", "#9FD8B4", "#F7BE94", "#BFB2E5"
TEXTO, ACENTO = "#34495E", "#2F6F9F"
COLOR_TIPO = {"Apartamento": "#6FB1DE", "Casa": "#6CC091",
              "Penthouse": "#9C89D6", "Studio": "#F0A062"}
MILLONES = FuncFormatter(lambda v, _: f"{v / 1e6:.0f}")


def _guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(VIS_DIR / nombre, dpi=160)
    plt.close(fig)


def crear_graficos():
    VIS_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(CLEAN_CSV)
    sns.set_theme(style="whitegrid", rc={"text.color": TEXTO, "axes.labelcolor": TEXTO,
                  "axes.titleweight": "bold", "grid.color": "#E8EEF3"})

    # 1. Distribucion de precios
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(df[TARGET], bins=25, kde=True, color=AZUL, ax=ax)
    ax.axvline(df[TARGET].median(), color=ACENTO, ls="--",
               label=f"Mediana: RD$ {df[TARGET].median() / 1e6:.1f} M")
    ax.axvline(df[TARGET].mean(), color="#D9824B", ls=":",
               label=f"Promedio: RD$ {df[TARGET].mean() / 1e6:.1f} M")
    ax.xaxis.set_major_formatter(MILLONES)
    ax.set(title="Distribución de precios", xlabel="Precio (millones RD$)", ylabel="Viviendas")
    ax.legend()
    _guardar(fig, "01_distribucion_precios.png")

    # 2. Boxplot por zona
    fig, ax = plt.subplots(figsize=(9, 5))
    orden = df.groupby("zona")[TARGET].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x=TARGET, y="zona", order=orden, color=VERDE, ax=ax)
    ax.xaxis.set_major_formatter(MILLONES)
    ax.set(title="Precio por zona", xlabel="Precio (millones RD$)", ylabel="")
    _guardar(fig, "02_boxplot_zona.png")

    # 3. Heatmap de correlacion
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = LinearSegmentedColormap.from_list("suave", [DURAZNO, "#FFFFFF", AZUL])
    sns.heatmap(df[NUMERIC + [TARGET, "precio_por_m2"]].corr(), annot=True, fmt=".2f",
                cmap=cmap, vmin=-1, vmax=1, linewidths=1, ax=ax)
    ax.set_title("Correlación entre variables numéricas")
    _guardar(fig, "03_heatmap_correlacion.png")

    # 4. Metros cuadrados vs precio
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=df, x="metros_cuadrados", y=TARGET, hue="tipo_propiedad",
                    palette=COLOR_TIPO, s=45, ax=ax)
    ax.yaxis.set_major_formatter(MILLONES)
    ax.set(title="Metros cuadrados vs. precio", xlabel="Metros cuadrados",
           ylabel="Precio (millones RD$)")
    ax.legend(title="Tipo")
    _guardar(fig, "04_metros_vs_precio.png")

    # 5. Comparacion por habitaciones
    fig, ax = plt.subplots(figsize=(9, 5))
    med = df.groupby("habitaciones")[TARGET].median()
    barras = ax.bar(med.index.astype(str), med.values, color=LAVANDA)
    conteo = df["habitaciones"].value_counts().sort_index()
    ax.bar_label(barras, labels=[f"RD$ {v / 1e6:.1f} M\n(n={n})" for v, n in zip(med, conteo)])
    ax.set_ylim(0, med.max() * 1.18)
    ax.yaxis.set_major_formatter(MILLONES)
    ax.set(title="Precio mediano según habitaciones", xlabel="Habitaciones",
           ylabel="Precio (millones RD$)")
    _guardar(fig, "05_precio_por_habitaciones.png")

    # 6. Precio por m2 segun zona
    fig, ax = plt.subplots(figsize=(9, 5))
    pm2 = df.groupby("zona")["precio_por_m2"].median().sort_values()
    barras = ax.barh(pm2.index, pm2.values, color=DURAZNO)
    ax.bar_label(barras, labels=[f"RD$ {v:,.0f}" for v in pm2], padding=4)
    ax.set_xlim(0, pm2.max() * 1.2)
    ax.set(title="Precio mediano por m² según zona", xlabel="RD$ por m²", ylabel="")
    _guardar(fig, "06_precio_m2_zona.png")

    # 8. Analisis temporal
    fig, ax = plt.subplots(figsize=(9, 5))
    trimestre = pd.to_datetime(df["fecha_publicacion"]).dt.to_period("Q").astype(str)
    serie = df.groupby(trimestre)["precio_por_m2"].median()
    ax.plot(serie.index, serie.values, color="#4FA678", marker="o", lw=2.5)
    ax.fill_between(serie.index, serie.values, color=VERDE, alpha=0.35)
    ax.set_ylim(0, serie.max() * 1.2)
    ax.tick_params(axis="x", rotation=45)
    ax.set(title="Precio mediano por m² por trimestre de publicación", xlabel="",
           ylabel="RD$ por m²")
    _guardar(fig, "08_tendencia_trimestral.png")

    # 7. Grafico interactivo con Plotly
    figp = px.scatter(df, x="metros_cuadrados", y=TARGET, color="tipo_propiedad",
                      color_discrete_map=COLOR_TIPO, template="plotly_white",
                      hover_data=["zona", "habitaciones", "banos", "estado_propiedad",
                                  "precio_por_m2"],
                      title="Explorador interactivo de viviendas",
                      labels={"metros_cuadrados": "Metros cuadrados", TARGET: "Precio (RD$)",
                              "tipo_propiedad": "Tipo"})
    figp.write_html(VIS_DIR / "07_interactivo_plotly.html", include_plotlyjs=True)
    log.info("Graficos guardados en %s", VIS_DIR.name)


matplotlib.rcParams["savefig.facecolor"] = "white"

if __name__ == "__main__":
    matplotlib.use("Agg")
    crear_graficos()
