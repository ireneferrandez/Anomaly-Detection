import numpy as np

from src.metrics import image_auroc, pixel_auroc


def test_image_auroc_perfect_and_random():
    labels = np.array([0, 0, 1, 1])
    perfect_scores = np.array([0.05, 0.15, 0.85, 0.95])
    assert image_auroc(labels, perfect_scores) == 1.0

    rng = np.random.default_rng(42)
    rand_labels = rng.integers(0, 2, size=200)
    rand_scores = rng.random(size=200)
    score = image_auroc(rand_labels, rand_scores)
    assert 0.35 <= score <= 0.65


def test_pixel_auroc_perfect():
    masks = np.zeros((2, 16, 16), dtype=int)
    masks[1, 4:8, 4:8] = 1
    anomaly_maps = masks.astype(float) * 0.9 + 0.05
    assert pixel_auroc(masks, anomaly_maps) == 1.0