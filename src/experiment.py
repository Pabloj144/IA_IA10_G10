"""Experimento completo del tema IA10: regresión + umbrales vs. clasificación directa.

Ejecutar:  python src/experiment.py            (GPU si está disponible)
Produce:   results/*.json, results/*.csv, paper/figs/*.pdf|png, models/*.joblib
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, mean_absolute_error, precision_recall_fscore_support,
                             r2_score, root_mean_squared_error)

import models as M
from thresholds import CLASSES, NECA_24H

ROOT = Path(__file__).resolve().parents[1]
RES, FIGS, MOD = ROOT / "results", ROOT / "paper" / "figs", ROOT / "models"
for d in (RES, FIGS, MOD):
    d.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [0, 1, 2, 3, 4]
N_BOOT = 1000
K = len(CLASSES)


# ----------------------------------------------------------------------------- métricas
def ece(proba, y, n_bins=10):
    """Error de calibración esperado (top-label)."""
    conf, pred = proba.max(1), proba.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def metrics(y, pred, proba=None):
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    out = {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
           "macro_precision": p.mean(), "macro_recall": r.mean()}
    for k, c in enumerate(CLASSES):
        out[f"P_{c}"], out[f"R_{c}"], out[f"F1_{c}"] = p[k], r[k], f[k]
    if proba is not None:
        Y = np.eye(K)[y]
        out["brier"] = float(((proba - Y) ** 2).sum(1).mean())
        out["log_loss"] = log_loss(y, proba, labels=range(K))
        out["ece"] = ece(proba, y)
        out["brier_Alto"] = brier_score_loss(y == K - 1, proba[:, K - 1])
    return out


def boot_ci(y, preds: dict, seed=0):
    """IC 95 % por bootstrap del F1-macro y diferencia pareada R - C."""
    rng = np.random.default_rng(seed)
    n = len(y)
    samples = {k: [] for k in preds}
    diff = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        vals = {k: f1_score(y[idx], v[idx], average="macro") for k, v in preds.items()}
        for k in preds:
            samples[k].append(vals[k])
        diff.append(vals["TabPFN-R (umbrales)"] - vals["TabPFN-C (directa)"])
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in samples.items()}
    d = np.array(diff)
    ci["diff_R_minus_C"] = [float(np.percentile(d, 2.5)), float(d.mean()), float(np.percentile(d, 97.5))]
    return ci


# ----------------------------------------------------------------------------- figuras
def plot_cm(y, pred, title, fname):
    cm = confusion_matrix(y, pred, labels=range(K))
    cmn = cm / cm.sum(1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.1f}%)", ha="center", va="center",
                    fontsize=8, color="white" if cmn[i, j] > 60 else "black")
    ax.set_xticks(range(K), CLASSES); ax.set_yticks(range(K), CLASSES)
    ax.set_xlabel("Clase predicha"); ax.set_ylabel("Clase real"); ax.set_title(title, fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{fname}.{ext}", dpi=200)
    plt.close(fig)
    return cm.tolist()


def plot_reliability(y, probas: dict, fname="fiabilidad_alto"):
    fig, ax = plt.subplots(figsize=(3.6, 3.1))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Calibración perfecta")
    bins = np.linspace(0, 1, 11)
    for (name, p), mk in zip(probas.items(), ["o", "s", "^"]):
        pa, ya = p[:, K - 1], (y == K - 1)
        xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (pa > lo) & (pa <= hi)
            if m.sum() >= 10:
                xs.append(pa[m].mean()); ys.append(ya[m].mean())
        ax.plot(xs, ys, marker=mk, ms=4, lw=1, label=name)
    ax.set_xlabel("Probabilidad predicha de «Alto»"); ax.set_ylabel("Frecuencia observada")
    ax.legend(fontsize=7); fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{fname}.{ext}", dpi=200)
    plt.close(fig)


def plot_series(te, res_r, station="Belisario", fname="serie_test"):
    m = (te["estacion"] == station).to_numpy()
    d = te[m]
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.plot(d["fecha"], d["pm25"], lw=0.7, color="k", label="Observado")
    ax.plot(d["fecha"], res_r["mean"][m], lw=0.7, color="tab:blue", label="TabPFN-R (media)")
    ax.fill_between(d["fecha"], res_r["quantiles"][m, 9], res_r["quantiles"][m, 89],
                    color="tab:blue", alpha=0.2, label="Intervalo 10–90 %")
    for t in M.THRESHOLDS:
        ax.axhline(t, color="tab:red", lw=0.6, ls=":")
    ax.set_ylabel("PM2.5 (µg/m³)"); ax.legend(fontsize=7, ncol=3, loc="upper left")
    ax.set_title(f"Estación {station}, conjunto de prueba 2017–2018", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIGS / f"{fname}.{ext}", dpi=200)
    plt.close(fig)


def plot_class_balance(df, fname="balance_clases"):
    tr, va, te = M.split(df)
    tab = pd.DataFrame({n: d["clase"].value_counts(normalize=True).sort_index() * 100
                        for n, d in [("Entrenamiento\n2005–2015", tr), ("Validación\n2016", va),
                                     ("Prueba\n2017–2018", te)]})
    tab.index = CLASSES
    ax = tab.T.plot(kind="bar", stacked=True, figsize=(3.6, 2.8),
                    color=["#4c9a2a", "#e0a800", "#c0392b"], rot=0)
    ax.set_ylabel("% de días-estación"); ax.legend(fontsize=7, title=None)
    ax.tick_params(labelsize=7)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        plt.savefig(FIGS / f"{fname}.{ext}", dpi=200)
    plt.close()


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    df = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv", parse_dates=["fecha"])
    tr, va, te = M.split(df)
    plot_class_balance(df)
    info = {"device": DEVICE, "n_total": len(df), "n_train": len(tr), "n_val": len(va),
            "n_test": len(te), "features": M.FEATURES,
            "balance": {n: d["clase"].value_counts().sort_index().tolist()
                        for n, d in [("train", tr), ("val", va), ("test", te)]}}

    # --- 1. Selección de hiperparámetros en validación (2016), semilla 0 --------------
    sub = M.subsample(tr, M.MAX_TRAIN, 0)
    Xs, Xv = sub[M.FEATURES].to_numpy(float), va[M.FEATURES].to_numpy(float)
    yv = va["clase"].to_numpy()
    grid = []
    for n_est in [4, 8]:
        r = M.RegressionThreshold(n_est, seed=0, device=DEVICE).fit(Xs, sub["pm25"].to_numpy())
        out = r.predict_all(Xv)
        for rule in ["media", "mediana", "prob-max"]:
            r.rule = rule
            grid.append({"modelo": "TabPFN-R", "n_estimators": n_est, "regla": rule,
                         "macro_f1_val": f1_score(yv, r.decide(out), average="macro")})
        for bal in [False, True]:
            c = M.DirectClassifier(n_est, bal, seed=0, device=DEVICE).fit(Xs, sub["clase"].to_numpy())
            grid.append({"modelo": "TabPFN-C", "n_estimators": n_est, "balance_probabilities": bal,
                         "macro_f1_val": f1_score(yv, c.predict_all(Xv)["pred"], average="macro")})
    for C in [0.01, 0.1, 1, 10]:
        for cw in [None, "balanced"]:
            lr = M.logistic(C, cw).fit(Xs, sub["clase"])
            grid.append({"modelo": "Reg. logística", "C": C, "class_weight": str(cw),
                         "macro_f1_val": f1_score(yv, lr.predict(Xv), average="macro")})
    grid = pd.DataFrame(grid)
    grid.to_csv(RES / "busqueda_hiperparametros.csv", index=False)
    best = {m: grid[grid.modelo == m].sort_values("macro_f1_val", ascending=False).iloc[0].to_dict()
            for m in grid.modelo.unique()}
    print(grid.round(4).to_string())
    bR, bC, bL = best["TabPFN-R"], best["TabPFN-C"], best["Reg. logística"]

    # --- 2. Entrenamiento final (2005–2016) y evaluación en prueba, 5 semillas --------
    trva = pd.concat([tr, va])
    Xt, yt = te[M.FEATURES].to_numpy(float), te["clase"].to_numpy()
    per_seed, keep = [], {}
    for s in SEEDS:
        sub = M.subsample(trva, M.MAX_TRAIN, s)
        Xs = sub[M.FEATURES].to_numpy(float)
        r = M.RegressionThreshold(int(bR["n_estimators"]), bR["regla"], s, DEVICE).fit(
            Xs, sub["pm25"].to_numpy())
        c = M.DirectClassifier(int(bC["n_estimators"]), bool(bC["balance_probabilities"]), s,
                               DEVICE).fit(Xs, sub["clase"].to_numpy())
        lr = M.logistic(float(bL["C"]), None if bL["class_weight"] == "None" else "balanced",
                        s).fit(Xs, sub["clase"])
        oR, oC = r.predict_all(Xt), c.predict_all(Xt)
        oL = {"proba": lr.predict_proba(Xt), "pred": lr.predict(Xt)}
        for name, o in [("TabPFN-R (umbrales)", oR), ("TabPFN-C (directa)", oC),
                        ("Reg. logística", oL)]:
            per_seed.append({"semilla": s, "modelo": name, **metrics(yt, o["pred"], o["proba"])})
        per_seed[-3].update({"MAE": mean_absolute_error(te["pm25"], oR["mean"]),
                             "RMSE": root_mean_squared_error(te["pm25"], oR["mean"]),
                             "R2": r2_score(te["pm25"], oR["mean"])})
        if s == 0:
            keep = {"R": oR, "C": oC, "L": oL}
            joblib.dump({"reg": r, "clf": c, "lr": lr, "features": M.FEATURES,
                         "estaciones": dict(enumerate(df["estacion"].astype("category").cat.categories))},
                        MOD / "modelos_semilla0.joblib")
        print(f"semilla {s} lista ({time.time() - t0:.0f} s)")

    pP = M.persistence(te)
    per_seed.append({"semilla": "-", "modelo": "Persistencia (sin IA)", **metrics(yt, pP),
                     "MAE": mean_absolute_error(te["pm25"], te["pm25_lag1"]),
                     "RMSE": root_mean_squared_error(te["pm25"], te["pm25_lag1"]),
                     "R2": r2_score(te["pm25"], te["pm25_lag1"])})
    maj = np.full_like(yt, np.bincount(trva["clase"]).argmax())
    per_seed.append({"semilla": "-", "modelo": "Clase mayoritaria", **metrics(yt, maj)})
    ps = pd.DataFrame(per_seed)
    ps.to_csv(RES / "metricas_por_semilla.csv", index=False)
    num = ps.drop(columns="semilla").groupby("modelo", sort=False)
    summary = num.mean().round(4).join(num.std().round(4), rsuffix="_sd")
    summary.to_csv(RES / "metricas_resumen.csv")
    print(summary[["accuracy", "accuracy_sd", "macro_f1", "macro_f1_sd", "R_Alto", "R_Alto_sd",
                   "brier", "ece"]].to_string())

    # --- 3. Matrices de confusión, IC bootstrap, excedencias y figuras (semilla 0) -----
    preds = {"TabPFN-R (umbrales)": keep["R"]["pred"], "TabPFN-C (directa)": keep["C"]["pred"],
             "Reg. logística": keep["L"]["pred"], "Persistencia (sin IA)": pP}
    cms = {
        "TabPFN-R (umbrales)": plot_cm(yt, keep["R"]["pred"], "TabPFN regresión + umbrales", "cm_regresion"),
        "TabPFN-C (directa)": plot_cm(yt, keep["C"]["pred"], "TabPFN clasificación directa", "cm_clasificacion"),
        "Reg. logística": plot_cm(yt, keep["L"]["pred"], "Regresión logística", "cm_logistica"),
        "Persistencia (sin IA)": plot_cm(yt, pP, "Persistencia (línea base)", "cm_persistencia"),
    }
    ci = boot_ci(yt, preds)
    exc = (te["pm25"] > NECA_24H).to_numpy()
    exceed = {k: {"n_excedencias": int(exc.sum()),
                  "detectadas_como_Alto": int((v[exc] == K - 1).sum())} for k, v in preds.items()}
    exceed["TabPFN-R (umbrales)"]["media_predicha_>50"] = int((keep["R"]["mean"][exc] > NECA_24H).sum())
    plot_reliability(yt, {"TabPFN-R": keep["R"]["proba"], "TabPFN-C": keep["C"]["proba"],
                          "Reg. logística": keep["L"]["proba"]})
    plot_series(te.reset_index(drop=True), keep["R"])
    # Ejemplos de prueba para la interfaz (sin la etiqueta usada en el entrenamiento).
    te.to_csv(ROOT / "data" / "processed" / "prueba_2017_2018.csv", index=False)

    json.dump({"info": info, "mejores_hiperparametros": best, "matrices_confusion": cms,
               "ic95_macro_f1": ci, "excedencias_norma_50": exceed,
               "tiempo_total_s": round(time.time() - t0, 1)},
              open(RES / "resultados.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps({"ic95": ci, "excedencias": exceed}, indent=1, ensure_ascii=False))
    print(f"Tiempo total: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0)
    main()
