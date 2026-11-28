"""Genera paper/tablas.tex a partir de results/ (para que el artículo sea reproducible)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
s = pd.read_csv(RES / "metricas_resumen.csv", index_col=0)
r = json.load(open(RES / "resultados.json", encoding="utf-8"))
ci = r["ic95_macro_f1"]
exc = r["excedencias_norma_50"]
ORDER = ["TabPFN-R (umbrales)", "TabPFN-C (directa)", "Reg. logística", "Persistencia (sin IA)",
         "Clase mayoritaria"]


def pm(m, c, d=3):
    v, sd = s.loc[m, c], s.loc[m].get(f"{c}_sd", float("nan"))
    if pd.isna(v):
        return "--"
    return f"{v:.{d}f}" + ("" if pd.isna(sd) or sd == 0 else f" $\\pm$ {sd:.{d}f}")


lines = [r"\begin{table}[t]\centering",
         r"\caption{Resultados en el conjunto de prueba (2017--2018, $n=7\,557$). Media $\pm$ desviación "
         r"estándar en 5 semillas de submuestreo; IC 95\,\% del F1-macro por \emph{bootstrap} (semilla 0).}",
         r"\label{tab:main}\setlength{\tabcolsep}{3pt}\resizebox{\textwidth}{!}{",
         r"\begin{tabular}{lcccccc}\hline",
         r"Estrategia & Exactitud & F1-macro & IC 95\,\% F1 & Recall Alto & Prec. Alto & Brier \\ \hline"]
for m in ORDER:
    c = ci.get(m)
    cis = f"[{c[0]:.3f}, {c[1]:.3f}]" if c else "--"
    lines.append(f"{m} & {pm(m,'accuracy')} & {pm(m,'macro_f1')} & {cis} & {pm(m,'R_Alto')} & "
                 f"{pm(m,'P_Alto')} & {pm(m,'brier')} \\\\")
lines += [r"\hline\end{tabular}}\end{table}", ""]

lines += [r"\begin{table}[t]\centering",
          r"\caption{Precisión (P), recall (R) y F1 por clase en prueba (media de 5 semillas).}",
          r"\label{tab:perclass}\scriptsize\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular}{lccccccccc}\hline",
          r" & \multicolumn{3}{c}{Bajo} & \multicolumn{3}{c}{Moderado} & \multicolumn{3}{c}{Alto} \\",
          r"Estrategia & P & R & F1 & P & R & F1 & P & R & F1 \\ \hline"]
for m in ORDER[:4]:
    vals = " & ".join(f"{s.loc[m, f'{k}_{c}']:.3f}" for c in ["Bajo", "Moderado", "Alto"]
                      for k in ["P", "R", "F1"])
    lines.append(f"{m} & {vals} \\\\")
lines += [r"\hline\end{tabular}\end{table}", ""]

lines += [r"\begin{table}[t]\centering",
          r"\caption{Calidad probabilística y de regresión en prueba (media de 5 semillas).}",
          r"\label{tab:calib}\scriptsize",
          r"\begin{tabular}{lccccc}\hline",
          r"Estrategia & Log-loss & ECE & Brier (Alto) & MAE ($\mu$g/m$^3$) & $R^2$ \\ \hline"]
for m in ORDER[:3]:
    lines.append(f"{m} & {pm(m,'log_loss')} & {pm(m,'ece')} & {pm(m,'brier_Alto')} & "
                 f"{pm(m,'MAE',2)} & {pm(m,'R2')} \\\\")
lines.append(f"Persistencia (sin IA) & -- & -- & -- & {pm('Persistencia (sin IA)','MAE',2)} & "
             f"{pm('Persistencia (sin IA)','R2')} \\\\")
lines += [r"\hline\end{tabular}\end{table}"]
(ROOT / "paper" / "tablas.tex").write_text("\n".join(lines), encoding="utf-8")

d = ci["diff_R_minus_C"]
print(s[["accuracy", "macro_f1", "R_Alto", "P_Alto", "brier", "ece"]].round(3).to_string())
print("diff R-C:", d, "\nexcedencias:", exc, "\nCM:", json.dumps(r["matrices_confusion"]))
print("best:", r["mejores_hiperparametros"])
