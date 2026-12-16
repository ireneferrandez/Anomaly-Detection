# MVTec AD Anomaly Detection

Data loading pipeline, visual inspection utilities, and evaluation metrics (Image-level and Pixel-level AUROC) for the MVTec Anomaly Detection dataset.

## Project Structure

```text
Anomaly-Detection/
├── src/
│   ├── __init__.py
│   ├── dataset.py      # Dataset download and PyTorch Dataset class
│   ├── metrics.py      # Image-level and pixel-level AUROC computation
│   └── visualize.py    # Sample grid generation per category
├── main.py             # Entry point for dataset verification and inspection
├── requirements.txt
└── .gitignore
```

## Setup & Usage

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the data verification and visual inspection pipeline:
```bash
python main.py
```

Generated sample grids will be saved under the `outputs/` directory.