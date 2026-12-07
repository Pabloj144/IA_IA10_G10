# IA10 · Regresión con umbrales oficiales vs. clasificación directa (KORI)

Proyecto de fin de ciclo de **Inteligencia Artificial (ICC604)** — Universidad del Azuay, LIDI.
**Grupo 10:** Pablo Dávila, Pablo Vásquez, Andres Barrera.

Pronóstico a un día del **nivel de riesgo por PM2.5** (Bajo ≤ 15, Moderado 15–25, Alto > 25 µg/m³,
umbrales de la OMS 2021) en 12 estaciones de Quito y Cuenca, comparando:

| Estrategia | Descripción |
|---|---|
| **TabPFN-R** | `TabPFNRegressor` (v2) predice PM2.5 continuo → se aplican los umbrales oficiales |
| **TabPFN-C** | `TabPFNClassifier` (v2) clasifica directamente el nivel de riesgo |
| Persistencia | Línea base sin IA: el nivel de mañana = el de hoy |
| Regresión logística | Línea base clásica de ML |

## Resultados principales (prueba 2017–2018, media de 5 semillas)

| Estrategia | Exactitud | F1-macro | Recall «Alto» | Precisión «Alto» | Brier |
|---|---|---|---|---|---|
| TabPFN-R (umbrales) | 0.749 | 0.711 | 0.457 | 0.802 | **0.350** |
| TabPFN-C (directa) | 0.728 | 0.718 | **0.739** | 0.604 | 0.377 |
| Regresión logística | 0.713 | 0.702 | 0.678 | 0.629 | 0.396 |
| Persistencia (sin IA) | 0.737 | 0.719 | 0.636 | 0.639 | – |

Tablas completas en `results/`, figuras en `paper/figs/` y el artículo en `paper/IA_IA10_G10.pdf`
(versión editable: `paper/IA_IA10_G10.docx`).

**Video de presentación (4:56, con subtítulos):** [ver en el navegador](https://pabloj144.github.io/IA_IA10_G10/video/Video.mp4) · archivo: [`video/Video.mp4`](video/Video.mp4)

## Estructura

```
instalar.bat         instala el entorno (.venv) con un doble clic
ejecutar_interfaz.bat abre la interfaz
data/raw/            CSV originales del MAATE (Portal de Datos Abiertos del Ecuador)
data/processed/      dataset.csv (features + etiqueta) y prueba_2017_2018.csv
src/thresholds.py    umbrales oficiales y clases
src/prepare_data.py  limpieza y construcción de características (sin fuga de datos)
src/models.py        TabPFN-R, TabPFN-C, regresión logística y persistencia
src/experiment.py    búsqueda de hiperparámetros, entrenamiento, evaluación, figuras
src/make_tables.py   genera las tablas LaTeX del artículo desde results/
app/app.py           interfaz Streamlit
models/              modelos entrenados (semilla 0)
results/             métricas, matrices de confusión, IC bootstrap, log
paper/               artículo LNCS (LaTeX), referencias y figuras
video/               guion y subtítulos del video
```

## Inicio rápido (Windows)

1. Instale **Python 3.12** desde https://www.python.org/downloads/ (marque *Add python.exe to PATH*).
2. Doble clic en **`instalar.bat`**. Crea `.venv` e instala todo; detecta solo si hay GPU NVIDIA
   (PyTorch con CUDA) o no (PyTorch para CPU). Requiere Internet y unos 3 GB de espacio.
3. Doble clic en **`ejecutar_interfaz.bat`**. Se abre la interfaz en http://localhost:8501.

La interfaz carga el modelo ya entrenado (`models/modelos_semilla0.joblib`), así que no hace falta volver
a correr el experimento para probarla. Funciona con GPU o sin ella. Con GPU NVIDIA cada predicción tarda
segundos; solo con CPU, TabPFN tarda unos 3 minutos por predicción (medido en un procesador de 16 hilos),
mientras que la regresión logística y la persistencia responden al instante.

## Cómo reproducir paso a paso (Windows, Python 3.12)

```powershell
# 1. Entorno
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # GPU NVIDIA
# (sin GPU: --index-url https://download.pytorch.org/whl/cpu)
.venv\Scripts\python -m pip install -r requirements.txt

# 2. Datos (los CSV ya están en data/raw; enlaces oficiales abajo)
cd src
..\.venv\Scripts\python prepare_data.py      # -> data/processed/dataset.csv (30 620 filas)

# 3. Experimento completo (≈ 35 min en RTX 5070; en CPU varias horas)
..\.venv\Scripts\python experiment.py        # -> results/, paper/figs/, models/
..\.venv\Scripts\python make_tables.py       # -> paper/tablas.tex
cd ..

# 4. Interfaz
.venv\Scripts\streamlit run app/app.py       # abre http://localhost:8501

# 5. Artículo (MiKTeX o Overleaf)
cd paper; pdflatex IA_IA10_G10; bibtex IA_IA10_G10; pdflatex IA_IA10_G10; pdflatex IA_IA10_G10
```

La primera vez TabPFN descarga los pesos de **TabPFN v2** desde Hugging Face (sin registro).
Las versiones 2.5 o posteriores requieren aceptar una licencia; por eso se fija `ModelVersion.V2`.

**Semillas:** `torch.manual_seed(0)`, `np.random.seed(0)`; submuestreo y modelos con semillas 0–4;
bootstrap con semilla 0 y 1000 remuestreos. La matriz de confusión del artículo corresponde a la semilla 0
(`results/resultados.json` → `matrices_confusion`).

## Diseño experimental

- **Datos:** promedios diarios 2005–2018 de PM2.5, NO2, CO, SO2 y PM10 por estación (MAATE).
- **Partición cronológica:** entrenamiento 2005–2015, validación 2016 (hiperparámetros), prueba 2017–2018.
  Modelo final entrenado con 2005–2016. TabPFN v2 admite 10 000 filas de contexto → submuestra
  estratificada por clase (5 semillas).
- **Features (16):** estación, PM2.5 de t−1, t−2, t−3, t−7, media/máx/desv. de 7 días, media de 30 días,
  NO2/CO/SO2 de t−1, mes, día de semana, sin/cos del día del año. Todas usan solo información hasta t−1.
- **Hiperparámetros (malla en validación, F1-macro):** TabPFN-R `n_estimators=4`, regla de prob. máxima;
  TabPFN-C `n_estimators=4`, `balance_probabilities=True`; LR `C=10`, `class_weight="balanced"`.
- **Métricas:** exactitud, P/R/F1 por clase y macro, Brier, log-loss, ECE, MAE/RMSE/R², IC 95 % bootstrap.

## Fuentes de datos

- Portal de Datos Abiertos del Ecuador — *Concentración de material particulado PM2.5 en el aire*:
  https://www.datosabiertos.gob.ec/dataset/concentracion-de-material-particulado-pm-2-5-en-el-aire
  (y los conjuntos equivalentes de PM10, NO2, CO y SO2 del mismo portal).
- Umbrales: OMS (2021) *Global air quality guidelines*; Acuerdo Ministerial 097-A (Registro Oficial,
  Ed. Especial 387, 4-nov-2015), Anexo 4 del Libro VI del TULSMA.
