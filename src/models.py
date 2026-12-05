"""Modelos y estrategias compartidos por el experimento y la interfaz.

Estrategias comparadas (tema IA10):
  R  - TabPFN en modo regresión: predice PM2.5 continuo y aplica los umbrales oficiales.
  C  - TabPFN en modo clasificación directa sobre las clases derivadas de los umbrales.
Líneas base:
  P  - Persistencia: el nivel de mañana es el de hoy (regla simple, sin IA).
  LR - Regresión logística multinomial (modelo clásico de ML).
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

from thresholds import THRESHOLDS, to_class

FEATURES = [
    "estacion_id", "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7",
    "pm25_media7", "pm25_max7", "pm25_std7", "pm25_media30",
    "no2_lag1", "co_lag1", "so2_lag1",
    "mes", "dia_semana", "doy_sin", "doy_cos",
]
CAT_IDX = [0]  # estacion_id es categórica
QUANTILES = np.round(np.linspace(0.01, 0.99, 99), 2).tolist()
TRAIN_YEARS = (2005, 2015)
VAL_YEAR = 2016
TEST_YEARS = (2017, 2018)
MAX_TRAIN = 10_000  # límite de pre-entrenamiento de TabPFN v2
BATCH = 500  # filas de prueba por lote en la GPU


def split(df: pd.DataFrame):
    y = df["fecha"].dt.year
    tr = df[(y >= TRAIN_YEARS[0]) & (y <= TRAIN_YEARS[1])]
    va = df[y == VAL_YEAR]
    te = df[(y >= TEST_YEARS[0]) & (y <= TEST_YEARS[1])]
    return tr, va, te


def subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Submuestreo estratificado por clase (TabPFN v2 admite hasta 10 000 filas)."""
    if len(df) <= n:
        return df
    frac = n / len(df)
    idx = [g.sample(frac=frac, random_state=seed).index for _, g in df.groupby("clase")]
    return df.loc[np.concatenate(idx)].sort_values("fecha")


def load_models(path):
    """Carga los modelos guardados en cualquier equipo.

    Se entrenaron en GPU; si el equipo no tiene CUDA, los tensores se pasan a CPU
    y los modelos TabPFN se configuran para predecir en CPU.
    """
    import io
    import joblib
    import torch
    import torch.storage
    if torch.cuda.is_available():
        return joblib.load(path)
    original = torch.storage._load_from_bytes
    torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), weights_only=False,
                                                          map_location="cpu")
    try:
        saved = joblib.load(path)
    finally:
        torch.storage._load_from_bytes = original
    for obj in saved.values():
        if hasattr(obj, "m") and hasattr(obj, "device"):
            obj.device = "cpu"
            obj.m.set_params(device="cpu")
            obj.m.to("cpu")
    return saved


def _tabpfn(kind: str, n_estimators: int, seed: int, device: str, **kw):
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    cls = TabPFNClassifier if kind == "clf" else TabPFNRegressor
    m = cls.create_default_for_version(ModelVersion.V2, device=device)
    m.set_params(n_estimators=n_estimators, random_state=seed,
                 categorical_features_indices=CAT_IDX, **kw)
    return m


def probs_from_quantiles(q: np.ndarray) -> np.ndarray:
    """Probabilidad de cada clase a partir de los cuantiles predichos (n, 99).

    P(y <= t) se obtiene interpolando la función de distribución definida por los
    cuantiles; luego P(clase k) = F(t_k) - F(t_{k-1}).
    """
    levels = np.asarray(QUANTILES)
    cdf = np.empty((q.shape[0], len(THRESHOLDS)))
    for i, row in enumerate(np.sort(q, axis=1)):
        cdf[i] = np.interp(THRESHOLDS, row, levels, left=0.0, right=1.0)
    p = np.diff(np.hstack([np.zeros((len(q), 1)), cdf, np.ones((len(q), 1))]), axis=1)
    p = np.clip(p, 1e-6, None)
    return p / p.sum(axis=1, keepdims=True)


class RegressionThreshold:
    """Estrategia R: regresión continua + umbrales oficiales."""

    def __init__(self, n_estimators=8, rule="media", seed=0, device="cuda"):
        self.n_estimators, self.rule, self.seed, self.device = n_estimators, rule, seed, device

    def fit(self, X, y_cont):
        self.m = _tabpfn("reg", self.n_estimators, self.seed, self.device)
        self.m.fit(X, y_cont)
        return self

    def predict_all(self, X):
        means, medians, qs = [], [], []
        for i in range(0, len(X), BATCH):  # por lotes para no agotar la memoria de la GPU
            out = self.m.predict(X[i:i + BATCH], output_type="main", quantiles=QUANTILES)
            means.append(np.asarray(out["mean"])); medians.append(np.asarray(out["median"]))
            qs.append(np.column_stack(out["quantiles"]))
        q = np.vstack(qs)
        res = {"mean": np.concatenate(means), "median": np.concatenate(medians),
               "quantiles": q, "proba": probs_from_quantiles(q)}
        res["pred"] = self.decide(res)
        return res

    def decide(self, res):
        if self.rule == "media":
            return to_class(res["mean"])
        if self.rule == "mediana":
            return to_class(res["median"])
        return res["proba"].argmax(1)  # "prob-max"


class DirectClassifier:
    """Estrategia C: TabPFN como clasificador directo de las clases de riesgo."""

    def __init__(self, n_estimators=8, balance=False, seed=0, device="cuda"):
        self.n_estimators, self.balance, self.seed, self.device = n_estimators, balance, seed, device

    def fit(self, X, y_cls):
        self.m = _tabpfn("clf", self.n_estimators, self.seed, self.device,
                         balance_probabilities=self.balance)
        self.m.fit(X, y_cls)
        return self

    def predict_all(self, X):
        p = np.vstack([self.m.predict_proba(X[i:i + BATCH]) for i in range(0, len(X), BATCH)])
        return {"proba": p, "pred": p.argmax(1)}


def logistic(C=1.0, class_weight=None, seed=0):
    num = [i for i in range(len(FEATURES)) if i not in CAT_IDX]
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_IDX),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
    ])
    return make_pipeline(pre, LogisticRegression(C=C, class_weight=class_weight,
                                                 max_iter=2000, random_state=seed))


def persistence(df: pd.DataFrame) -> np.ndarray:
    return to_class(df["pm25_lag1"].to_numpy())
