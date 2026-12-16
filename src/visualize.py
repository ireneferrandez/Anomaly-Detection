from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image


def save_category_grid(dataset_root: Path, category: str, output_dir: Path, num_samples: int = 8) -> None:
    test_dir = dataset_root / category / "test"
    image_paths = sorted(test_dir.rglob("*.png"))[:num_samples]

    cols = 4
    rows = (len(image_paths) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = axes.flatten()

    for ax, img_path in zip(axes, image_paths):
        ax.imshow(Image.open(img_path))
        ax.set_title(img_path.parent.name, fontsize=10)
        ax.axis("off")

    for ax in axes[len(image_paths):]:
        ax.axis("off")

    output_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_dir / f"check_{category}.png", dpi=150)
    plt.close(fig)