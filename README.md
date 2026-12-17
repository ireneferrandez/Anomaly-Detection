# Detección de defectos industriales en MVTec AD

Comparativa entre un enfoque supervisado tradicional (**ResNet** con *transfer learning*) y un enfoque basado en modelos fundacionales sin entrenamiento sobre defectos (**DINOv2 + PatchCore**) sobre el dataset **MVTec AD** (primera iteración con la categoría `bottle`).

La idea central es contrastar dos filosofías en inspección visual industrial: aprender qué es un defecto a partir de ejemplos etiquetados frente a modelar únicamente la distribución de piezas en buen estado (`good`) para detectar y localizar anomalías —incluidos defectos no vistos durante el entrenamiento— mediante puntuaciones de imagen y mapas de anomalía (*image AUROC* y *pixel AUROC*).

## Estructura del repositorio (rama `alopalm-dev1`)

- `src/`: módulos reutilizables del paquete:
  - `dataset.py`: descarga/carga del dataset MVTec AD y clase `Dataset` de PyTorch.
  - `metrics.py`: cálculo de *image AUROC* y *pixel AUROC*.
  - `visualize.py`: generación de rejillas de muestras y máscaras por categoría.
  - `splits.py`: generación de particiones estratificadas sin fuga de datos (*data leakage*) para comparar ResNet y PatchCore sobre un conjunto de test común.
- `scripts/`: puntos de entrada ejecutables por CLI (por ejemplo, `make_splits.py` y futuros scripts de entrenamiento/evaluación).
- `notebooks/`: exploración visual, comprobaciones y análisis comparativo de resultados.
- `tests/`: pruebas unitarias y de cordura para métricas y particiones.
- `main.py`: punto de entrada para verificación e inspección inicial del dataset.
- `pyproject.toml`: configuración del proyecto, dependencias, herramientas (`ruff`, `pytest`) y gestión con `uv`.
- `.gitignore`: exclusión de entornos virtuales, cachés, datos, CSVs generados, pesos y salidas locales.

## Entorno y uso con `uv`

1. Instala dependencias y herramientas de desarrollo:

   ```powershell
   uv sync --extra dev