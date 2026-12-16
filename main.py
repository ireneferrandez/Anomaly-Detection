from pathlib import Path
from src.dataset import MVTecDataset, download_mvtec
from src.visualize import save_category_grid


def main() -> None:
    dataset_root = download_mvtec()
    output_dir = Path("outputs")
    categories = ["bottle", "carpet", "screw"]

    for category in categories:
        train_ds = MVTecDataset(dataset_root, category, split="train")
        test_ds = MVTecDataset(dataset_root, category, split="test")
        good_count = sum(1 for _, label, _ in test_ds.samples if label == 0)
        defect_count = len(test_ds) - good_count

        print(f"{category}: train={len(train_ds)} | test={len(test_ds)} (good={good_count}, defect={defect_count})")
        save_category_grid(dataset_root, category, output_dir)


if __name__ == "__main__":
    main()