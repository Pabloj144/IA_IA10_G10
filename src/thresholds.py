"""Umbrales oficiales de PM2.5 (promedio de 24 h, µg/m³) usados para definir el nivel de riesgo.

- 15 µg/m³  : nivel guía de la OMS 2021 para 24 h (AQG).
- 25 µg/m³  : objetivo intermedio 4 de la OMS 2021 (IT-4).
- 50 µg/m³  : límite máximo permisible de 24 h de la Norma Ecuatoriana de Calidad
              del Aire Ambiente (Acuerdo Ministerial 097-A, Libro VI, Anexo 4, 2015).
"""
import numpy as np

THRESHOLDS = [15.0, 25.0]
CLASSES = ["Bajo", "Moderado", "Alto"]
CLASS_DESC = [
    "≤ 15 µg/m³ (cumple la guía OMS 2021)",
    "15–25 µg/m³ (sobre la guía OMS, dentro del objetivo IT-4)",
    "> 25 µg/m³ (excede IT-4; incluye excedencias de la norma ecuatoriana)",
]
NECA_24H = 50.0  # excedencia legal, se analiza aparte por ser muy rara (0,3 %)


def to_class(values) -> np.ndarray:
    """Convierte concentraciones continuas en el índice de clase (0..2)."""
    return np.digitize(np.asarray(values, dtype=float), THRESHOLDS, right=True)
