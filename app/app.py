"""Interfaz Streamlit del tema IA10 (KORI): regresión con umbrales vs. clasificación directa.

Ejecutar desde la raíz del proyecto:
    .venv\\Scripts\\streamlit run app/app.py
"""
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import models as M  # noqa: E402
from experiment import metrics  # noqa: E402
from thresholds import CLASS_DESC, CLASSES, THRESHOLDS  # noqa: E402

st.set_page_config(page_title="KORI · Riesgo PM2.5", page_icon="🌫️", layout="wide")
COLORS = ["#4c9a2a", "#e0a800", "#c0392b"]
STRATS = {
    "TabPFN-R: regresión + umbrales oficiales": "R",
    "TabPFN-C: clasificación directa": "C",
    "Regresión logística (línea base ML)": "L",
    "Persistencia: mañana = hoy (línea base sin IA)": "P",
}


@st.cache_data
def load_dataset():
    return pd.read_csv(ROOT / "data" / "processed" / "dataset.csv", parse_dates=["fecha"])


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource(show_spinner="Entrenando el modelo…")
def train(kind, n_est, rule, balance, n_train, seed, C):
    df = load_dataset()
    tr, va, _ = M.split(df)
    sub = M.subsample(pd.concat([tr, va]), n_train, seed)
    X = sub[M.FEATURES].to_numpy(float)
    if kind == "R":
        return M.RegressionThreshold(n_est, rule, seed, device()).fit(X, sub["pm25"].to_numpy())
    if kind == "C":
        return M.DirectClassifier(n_est, balance, seed, device()).fit(X, sub["clase"].to_numpy())
    return M.logistic(C, "balanced", seed).fit(X, sub["clase"])


@st.cache_resource
def load_saved():
    p = ROOT / "models" / "modelos_semilla0.joblib"
    return M.load_models(p) if p.exists() else None


def predict(kind, model, df, progress=False):
    if kind == "P":
        pred = M.persistence(df)
        return {"pred": pred, "proba": np.eye(3)[pred]}
    X = df[M.FEATURES].to_numpy(float)
    if kind == "L":
        return {"pred": model.predict(X), "proba": model.predict_proba(X)}
    if not progress or len(X) <= M.BATCH:
        return model.predict_all(X)
    bar = st.progress(0.0, text=f"TabPFN prediciendo {len(X):,} filas en la GPU…")
    parts = []
    for i in range(0, len(X), M.BATCH):
        parts.append(model.predict_all(X[i:i + M.BATCH]))
        bar.progress(min(1.0, (i + M.BATCH) / len(X)))
    bar.empty()
    return {k: (np.vstack if parts[0][k].ndim > 1 else np.concatenate)([p[k] for p in parts])
            for k in parts[0]}


@st.cache_data(show_spinner=False, max_entries=20)
def predict_cached(key, _model, kind, df):
    """Guarda en caché las predicciones de un conjunto (key identifica modelo y datos)."""
    return predict(kind, _model, df, progress=True)


def cm_figure(y, pred, normalize):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y, pred, labels=range(3))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    z = cmn if normalize else cm
    text = [[f"{cm[i, j]}<br>({cmn[i, j]:.1f} %)" for j in range(3)] for i in range(3)]
    fig = go.Figure(go.Heatmap(z=z, x=CLASSES, y=CLASSES, text=text, texttemplate="%{text}",
                               colorscale="Blues", showscale=False))
    fig.update_layout(xaxis_title="Clase predicha", yaxis_title="Clase real", height=380,
                      yaxis_autorange="reversed", margin=dict(l=10, r=10, t=30, b=10))
    return fig, cm


# ----------------------------------------------------------------------------- UI
st.title("🌫️ KORI · Nivel de riesgo de PM2.5 para mañana")
st.caption("Tema IA10 · Regresión con umbrales oficiales frente a clasificación directa con TabPFN · "
           "Grupo 10 · Universidad del Azuay")

with st.sidebar:
    st.header("1. Modelo")
    strat_name = st.selectbox("Estrategia", list(STRATS))
    kind = STRATS[strat_name]
    source = "Entrenar ahora"
    n_est, rule, balance, C, n_train, seed = 4, "prob-max", True, 10.0, M.MAX_TRAIN, 0
    if kind in "RCL":
        source = st.radio("Origen", ["Cargar modelo guardado (semilla 0)", "Entrenar ahora"])
    if source == "Entrenar ahora" and kind in "RCL":
        st.caption("Valores por defecto = los elegidos por la búsqueda en malla (validación 2016).")
        if kind in "RC":
            n_est = st.select_slider("n_estimators (ensamble TabPFN)", [1, 2, 4, 8, 16], 4)
        if kind == "R":
            rule = st.selectbox("Regla de decisión", ["prob-max", "media", "mediana"])
        if kind == "C":
            balance = st.checkbox("balance_probabilities", True)
        if kind == "L":
            C = st.select_slider("C (regularización)", [0.01, 0.1, 1.0, 10.0], 10.0)
        n_train = st.slider("Filas de entrenamiento (submuestra estratificada)", 1000, M.MAX_TRAIN,
                            M.MAX_TRAIN, 1000)
        seed = st.number_input("Semilla", 0, 99, 0)
    st.divider()
    st.header("2. Datos a evaluar")
    up = st.file_uploader("CSV con las columnas del dataset procesado (opcional)", type="csv")
    st.caption("Si no se sube nada se usa el conjunto de prueba 2017–2018 (MAATE).")
    sample = st.checkbox("Evaluar solo una muestra de 1 000 filas (más rápido para la demo)",
                         device() == "cpu")
    if device() == "cpu" and kind in "RC":
        st.warning("Este equipo no tiene GPU NVIDIA: TabPFN funciona en CPU, pero es mucho más lento "
                   "(en un procesador de 16 hilos, predecir un caso nuevo tarda unos 3 minutos y "
                   "evaluar la muestra de 1 000 filas, bastante más). "
                   "La regresión logística y la persistencia responden al instante.")

df = load_dataset()
_, _, test = M.split(df)
data = pd.read_csv(up, parse_dates=["fecha"]) if up is not None else test.copy()
missing = [c for c in M.FEATURES if c not in data.columns]
if missing:
    st.error(f"Al CSV le faltan columnas: {missing}")
    st.stop()
if sample and len(data) > 1000:
    data = data.sample(1000, random_state=0).sort_values(["fecha", "estacion"]).reset_index(drop=True)

model = None
if kind in "RCL":
    if source.startswith("Cargar") and load_saved() is not None:
        model = load_saved()[{"R": "reg", "C": "clf", "L": "lr"}[kind]]
    else:
        model = train(kind, n_est, rule, balance, n_train, int(seed), C)

tab_d, tab_e, tab_p = st.tabs(["📊 Datos y características", "✅ Evaluación y matriz de confusión",
                               "🔮 Predecir un caso nuevo"])

with tab_d:
    c1, c2, c3 = st.columns(3)
    tr, va, te = M.split(df)
    c1.metric("Entrenamiento 2005–2015", f"{len(tr):,} filas")
    c2.metric("Validación 2016", f"{len(va):,} filas")
    c3.metric("Prueba 2017–2018", f"{len(te):,} filas")
    st.markdown("**Clases (umbrales oficiales de PM2.5, 24 h):** " +
                " · ".join(f"**{c}** {d}" for c, d in zip(CLASSES, CLASS_DESC)))
    bal = pd.DataFrame({n: d["clase"].value_counts(normalize=True).sort_index().values * 100
                        for n, d in [("Entrenamiento", tr), ("Validación", va), ("Prueba", te)]},
                       index=CLASSES).round(1)
    st.dataframe(bal.style.format("{:.1f} %"), use_container_width=True)
    st.markdown("**Características** (todas calculadas con información hasta el día anterior, "
                "sin fuga de datos): " + ", ".join(f"`{f}`" for f in M.FEATURES))
    st.dataframe(data.head(200), use_container_width=True, height=260)

with tab_e:
    if "clase" not in data.columns:
        st.info("El CSV no tiene la columna `clase`; solo se pueden hacer predicciones.")
    else:
        key = (kind, source, n_est, rule, balance, C, n_train, int(seed),
               up.name if up is not None else "test", len(data))
        if st.button("▶ Ejecutar el modelo sobre estos datos", type="primary"):
            st.session_state["eval_key"] = key
        if st.session_state.get("eval_key") != key:
            st.info(f"Modelo listo. Pulse el botón para predecir {len(data):,} filas y calcular "
                    "las métricas y la matriz de confusión.")
        else:
            out = predict_cached(key, model, kind, data)
            y = data["clase"].to_numpy().astype(int)
            m = metrics(y, out["pred"], out["proba"] if kind != "P" else None)
            base = metrics(y, M.persistence(data))
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Exactitud", f"{m['accuracy']:.3f}", f"{m['accuracy'] - base['accuracy']:+.3f} vs persistencia")
            k2.metric("F1-macro", f"{m['macro_f1']:.3f}", f"{m['macro_f1'] - base['macro_f1']:+.3f} vs persistencia")
            k3.metric("Recall «Alto»", f"{m['R_Alto']:.3f}", f"{m['R_Alto'] - base['R_Alto']:+.3f} vs persistencia")
            k4.metric("Precisión «Alto»", f"{m['P_Alto']:.3f}", f"{m['P_Alto'] - base['P_Alto']:+.3f} vs persistencia")
            left, right = st.columns([1, 1])
            with left:
                norm = st.toggle("Normalizar por fila (%)", True)
                fig, cm = cm_figure(y, out["pred"], norm)
                st.plotly_chart(fig, use_container_width=True)
                fn = cm[2, :2].sum()
                fp = cm[:2, 2].sum()
                st.markdown(f"- **Falsos negativos de «Alto»** (días de riesgo no alertados): **{fn}**\n"
                            f"- **Falsos positivos de «Alto»** (falsas alarmas): **{fp}**\n"
                            "- En salud pública un FN es más costoso: la población sensible no recibe aviso.")
            with right:
                rep = pd.DataFrame({c: [m[f"P_{c}"], m[f"R_{c}"], m[f"F1_{c}"]] for c in CLASSES},
                                   index=["Precisión", "Recall", "F1"]).T
                st.dataframe(rep.style.format("{:.3f}"), use_container_width=True)
                if kind != "P":
                    st.markdown(f"Calibración: Brier = **{m['brier']:.3f}**, ECE = **{m['ece']:.3f}**, "
                                f"log-loss = **{m['log_loss']:.3f}**")
                if kind == "R":
                    est = st.selectbox("Estación", sorted(data["estacion"].unique()))
                    mk = (data["estacion"] == est).to_numpy()
                    g = go.Figure()
                    g.add_scatter(x=data["fecha"][mk], y=data["pm25"][mk], name="Observado", line=dict(width=1))
                    g.add_scatter(x=data["fecha"][mk], y=out["mean"][mk], name="TabPFN-R", line=dict(width=1))
                    for t in THRESHOLDS:
                        g.add_hline(y=t, line_dash="dot", line_color="red")
                    g.update_layout(height=300, yaxis_title="PM2.5 (µg/m³)", margin=dict(t=10, b=10))
                    st.plotly_chart(g, use_container_width=True)
            res = data[["fecha", "estacion"]].copy()
            res["real"] = [CLASSES[i] for i in y]
            res["predicho"] = [CLASSES[i] for i in out["pred"]]
            st.download_button("Descargar predicciones (CSV)", res.to_csv(index=False).encode("utf-8"),
                               "predicciones.csv", "text/csv")


with tab_p:
    st.markdown("Ingrese las mediciones **de hoy y días anteriores** para pronosticar el nivel de **mañana**.")
    cats = list(df["estacion"].astype("category").cat.categories)
    a, b, c = st.columns(3)
    est = a.selectbox("Estación de monitoreo", cats, index=cats.index("Belisario"))
    dia = a.date_input("Fecha a pronosticar (mañana)", date(2018, 8, 15))
    l1 = b.number_input("PM2.5 de hoy (µg/m³)", 0.0, 600.0, 22.0)
    l2 = b.number_input("PM2.5 de ayer", 0.0, 600.0, 20.0)
    l3 = b.number_input("PM2.5 de hace 2 días", 0.0, 600.0, 19.0)
    l7 = b.number_input("PM2.5 de hace 6 días", 0.0, 600.0, 17.0)
    m7 = c.number_input("Media PM2.5 últimos 7 días", 0.0, 600.0, 19.0)
    x7 = c.number_input("Máximo PM2.5 últimos 7 días", 0.0, 600.0, 24.0)
    s7 = c.number_input("Desv. estándar últimos 7 días", 0.0, 200.0, 3.0)
    m30 = c.number_input("Media PM2.5 últimos 30 días", 0.0, 600.0, 18.0)
    d1, d2, d3 = st.columns(3)
    no2 = d1.number_input("NO2 de hoy (µg/m³)", 0.0, 500.0, 25.0)
    co = d2.number_input("CO de hoy (mg/m³)", 0.0, 50.0, 0.8)
    so2 = d3.number_input("SO2 de hoy (µg/m³)", 0.0, 500.0, 8.0)
    doy = dia.timetuple().tm_yday
    row = pd.DataFrame([{
        "estacion_id": cats.index(est), "pm25_lag1": l1, "pm25_lag2": l2, "pm25_lag3": l3,
        "pm25_lag7": l7, "pm25_media7": m7, "pm25_max7": x7, "pm25_std7": s7, "pm25_media30": m30,
        "no2_lag1": no2, "co_lag1": co, "so2_lag1": so2, "mes": dia.month, "dia_semana": dia.weekday(),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25)}])
    if st.button("Predecir nivel de riesgo", type="primary"):
        o = predict(kind, model, row)
        k = int(o["pred"][0])
        st.markdown(f"<h2 style='color:{COLORS[k]}'>Nivel previsto: {CLASSES[k]}</h2>"
                    f"<p>{CLASS_DESC[k]}</p>", unsafe_allow_html=True)
        if kind == "R":
            q = o["quantiles"][0]
            st.write(f"PM2.5 previsto: **{o['mean'][0]:.1f} µg/m³** "
                     f"(intervalo 10–90 %: {q[9]:.1f} – {q[89]:.1f})")
        st.bar_chart(pd.DataFrame({"Probabilidad": o["proba"][0]}, index=CLASSES))
