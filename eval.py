"""Métricas de evaluación para detección y localización de anomalías."""
import numpy as np
from sklearn.metrics import roc_auc_score


def image_auroc(labels, scores):
    """labels: (N,) con 0/1. scores: (N,) puntuación de anomalía por imagen."""
    return roc_auc_score(np.asarray(labels), np.asarray(scores))


def pixel_auroc(masks, anomaly_maps):
    """masks: (N,H,W) binarias. anomaly_maps: (N,H,W), misma resolución que las máscaras.

    Si tu mapa sale a menor resolución (p. ej. 28x28), súbelo antes con
    interpolación bilineal y suavízalo con un filtro gaussiano (sigma=4).
    """
    masks = np.asarray(masks).astype(int).ravel()
    maps = np.asarray(anomaly_maps).ravel()
    return roc_auc_score(masks, maps)


if __name__ == "__main__":
    # Test de cordura: con puntuaciones aleatorias el AUROC debe rondar 0.5.
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    print("image AUROC aleatorio:", round(image_auroc(labels, rng.random(200)), 3))

    masks = (rng.random((20, 64, 64)) > 0.95).astype(int)
    print("pixel AUROC aleatorio:", round(pixel_auroc(masks, rng.random((20, 64, 64))), 3))

    # Y con puntuaciones perfectas debe dar 1.0.
    print("image AUROC perfecto:", image_auroc(labels, labels.astype(float)))
