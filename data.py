"""Dataset de MVTec AD.

Estructura esperada en disco:
    root/<categoria>/train/good/*.png
    root/<categoria>/test/good/*.png
    root/<categoria>/test/<tipo_defecto>/*.png
    root/<categoria>/ground_truth/<tipo_defecto>/<nombre>_mask.png

Las imágenes buenas de test NO tienen máscara: se devuelve una máscara vacía.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
    "wood", "zipper",
]


class MVTecDataset(Dataset):
    def __init__(self, root, category, split="train", img_size=256):
        assert split in ("train", "test")
        self.root = Path(root) / category
        self.split = split
        self.img_size = img_size

        # Solo resize (sin crop) para que imagen y máscara sigan alineadas.
        self.img_tf = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.mask_tf = T.Compose([
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor(),
        ])

        self.samples = []  # (ruta_imagen, ruta_mascara|None, etiqueta, tipo_defecto)
        split_dir = self.root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"No existe {split_dir}")

        for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for img_path in sorted(defect_dir.glob("*.png")):
                if defect == "good":
                    self.samples.append((img_path, None, 0, "good"))
                else:
                    mask_path = (self.root / "ground_truth" / defect
                                 / f"{img_path.stem}_mask.png")
                    if not mask_path.exists():
                        raise FileNotFoundError(f"Falta la máscara {mask_path}")
                    self.samples.append((img_path, mask_path, 1, defect))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path, label, defect = self.samples[idx]
        image = self.img_tf(Image.open(img_path).convert("RGB"))
        if mask_path is None:
            mask = torch.zeros(1, self.img_size, self.img_size)
        else:
            mask = self.mask_tf(Image.open(mask_path).convert("L"))
            mask = (mask > 0.5).float()
        return {
            "image": image,
            "mask": mask,
            "label": label,
            "defect_type": defect,
            "path": str(img_path),
        }


def denormalize(x):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1)


if __name__ == "__main__":
    # Comprobación rápida: python data.py /ruta/mvtec bottle
    import sys
    from collections import Counter

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root, category = sys.argv[1], sys.argv[2]
    for split in ("train", "test"):
        ds = MVTecDataset(root, category, split)
        counts = Counter(s[3] for s in ds.samples)
        print(f"{category} / {split}: {len(ds)} imágenes -> {dict(counts)}")

    ds = MVTecDataset(root, category, "test")
    defective = [i for i, s in enumerate(ds.samples) if s[2] == 1][:5]
    fig, axes = plt.subplots(2, len(defective), figsize=(3 * len(defective), 6))
    for col, i in enumerate(defective):
        item = ds[i]
        axes[0, col].imshow(denormalize(item["image"]).permute(1, 2, 0))
        axes[0, col].set_title(item["defect_type"])
        axes[1, col].imshow(item["mask"][0], cmap="gray")
        for r in range(2):
            axes[r, col].axis("off")
    plt.tight_layout()
    plt.savefig(f"check_{category}.png", dpi=100)
    print(f"Guardado check_{category}.png")
