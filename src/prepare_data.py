"""Preprocesamiento de los datos de calidad del aire del MAATE (Portal de Datos Abiertos del Ecuador).

Entrada : data/raw/maate_concentracion{pm25,pm10,no2,co,so2}_2021diciembre.csv
          (promedios diarios por estación, 2005-2021).
Salida  : data/processed/dataset.csv  -> una fila por (estación, día objetivo) con
          características conocidas hasta el día anterior y la etiqueta del día objetivo.

Tarea: pronóstico a un día (t+1) de PM2.5 promedio de 24 h y de su nivel de riesgo.
Todas las características usan solo información hasta el día t, por lo que no hay
fuga de información del día que se predice.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from thresholds import to_class

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
# Nombres de estación escritos de dos formas en el archivo original.
STATION_FIX = {"Guamani": "Guamaní", "San_Antonio": "San Antonio de Pichincha",
               "Colegio Carlos Arizaga Vega": "Colegio Carlos Arízaga Vega"}
CUENCA = {"Edificio Alcaldia de Cuenca AT", "Colegio Carlos Arízaga Vega"}
POLLUTANTS = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2", "co": "CO", "so2": "SO2"}


def load(code: str) -> pd.DataFrame:
    col = POLLUTANTS[code]
    df = pd.read_csv(RAW / f"maate_concentracion{code}_2021diciembre.csv", sep=";",
                     decimal=",", encoding="latin-1")
    df["fecha"] = pd.to_datetime(
        df[["ANIO", "CODMES", "DIA"]].set_axis(["year", "month", "day"], axis=1), errors="coerce")
    df = df.dropna(subset=["fecha"])
    df = df.rename(columns={"ESTACION": "estacion", "CANT": "canton", col: code})
    df["estacion"] = df["estacion"].str.strip().replace(STATION_FIX)
    df = df[["estacion", "fecha", code]]
    df[code] = pd.to_numeric(df[code].astype(str).str.strip().str.replace(",", ".", regex=False),
                             errors="coerce")
    # Limpieza: valores negativos o físicamente imposibles se eliminan.
    df.loc[(df[code] < 0) | (df[code] > 1000), code] = np.nan
    # Duplicados (misma estación y fecha): se promedian.
    return df.groupby(["estacion", "fecha"], as_index=False)[code].mean()


def build() -> pd.DataFrame:
    base = load("pm25")
    for code in ["pm10", "no2", "co", "so2"]:
        base = base.merge(load(code), on=["estacion", "fecha"], how="left")

    rows = []
    for est, g in base.groupby("estacion"):
        # Calendario diario completo por estación, para que los rezagos sean días reales.
        g = g.set_index("fecha").asfreq("D")
        g["estacion"] = est
        f = pd.DataFrame(index=g.index)
        f["estacion"] = est
        f["ciudad"] = "Cuenca" if est in CUENCA else "Quito"
        p = g["pm25"]
        for k in [1, 2, 3, 7]:
            f[f"pm25_lag{k}"] = p.shift(k)
        f["pm25_media7"] = p.shift(1).rolling(7, min_periods=4).mean()
        f["pm25_max7"] = p.shift(1).rolling(7, min_periods=4).max()
        f["pm25_std7"] = p.shift(1).rolling(7, min_periods=4).std()
        f["pm25_media30"] = p.shift(1).rolling(30, min_periods=15).mean()
        for code in ["pm10", "no2", "co", "so2"]:
            f[f"{code}_lag1"] = g[code].shift(1)
        doy = f.index.day_of_year
        f["mes"] = f.index.month
        f["dia_semana"] = f.index.day_of_week
        f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        f["pm25"] = p  # objetivo continuo (día t+1 respecto de los rezagos)
        rows.append(f.reset_index())
    df = pd.concat(rows, ignore_index=True)
    df = df.dropna(subset=["pm25", "pm25_lag1"])  # objetivo y persistencia disponibles
    df["clase"] = to_class(df["pm25"].to_numpy())
    df["estacion_id"] = df["estacion"].astype("category").cat.codes
    return df.sort_values(["fecha", "estacion"]).reset_index(drop=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = build()
    df.to_csv(OUT / "dataset.csv", index=False)
    print(df.shape)
    print(df.groupby(df.fecha.dt.year)["clase"].value_counts().unstack(fill_value=0))
    print(df["clase"].value_counts(normalize=True).sort_index())
