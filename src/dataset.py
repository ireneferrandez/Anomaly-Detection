from pathlib import Path
import kagglehub
from PIL import Image
from torch.utils.data import Dataset


def download_mvtec(target_dir: str = "data/mvtec") -> Path:
    target_path = Path(target_dir)
    if target_path.exists():
        return target_path

    downloaded_path = Path(kagglehub.dataset_download("ipythonx/mvtec-ad"))
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.symlink_to(downloaded_path, target_is_directory=True)
    return target_path


class MVTecDataset(Dataset):
    def __init__(self, root: Path, category: str, split: str = "train", transform=None):
        self.root = Path(root) / category / split
        self.transform = transform
        self.samples = self._load_samples()

    def _load_samples(self) -> list[tuple[Path, int, str]]:
        samples = []
        for defect_dir in sorted(self.root.iterdir()):
            if not defect_dir.is_dir():
                continue
            label = 0 if defect_dir.name == "good" else 1
            for img_path in sorted(defect_dir.glob("*.png")):
                samples.append((img_path, label, defect_dir.name))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label, defect_type = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, defect_type