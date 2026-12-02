"""
Real Blood Cancer (C-NMC 2019 ALL Leukemia) Dataset Acquisition,
Preprocessing, Directory Splitting, Augmentation, and DataLoader Utilities.

Supports:
1. Hugging Face Hub (`dwb2023/cnmc-leukemia-2019`, 10,661 real microscopic images)
2. Kaggle API (`andrewmvd/leukemia-classification`)
3. Local raw dataset folders containing `all`/`hem` or `leukemic`/`normal` subdirectories
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from config import (
    CLASS_ALIASES,
    CLASS_NAMES,
    CLASS_TO_IDX,
    DEFAULT_BATCH_SIZE,
    DEFAULT_TEST_SPLIT,
    DEFAULT_TRAIN_SPLIT,
    DEFAULT_VAL_SPLIT,
    DYNAMIC_VAL_RATIO,
    HF_DATASET_REPO,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    KAGGLE_DATASET_SLUG,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SAMPLES_DIR,
    SUPPORTED_IMAGE_EXTENSIONS,
)


def normalize_class_label(raw_label: object) -> Optional[str]:
    """Map dataset-specific labels (e.g. 'hem', 'healthy', 'all', 'cancer') to canonical names."""
    if raw_label is None:
        return None
    key = str(raw_label).strip().lower()
    return CLASS_ALIASES.get(key)


def get_transforms(image_size: int = IMAGE_SIZE) -> Dict[str, transforms.Compose]:
    """Build standard ImageNet-normalized training (augmented) and evaluation transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=30),
            transforms.RandomAffine(
                degrees=0,
                translate=(0.06, 0.06),
                scale=(0.92, 1.08),
            ),
            transforms.ColorJitter(
                brightness=0.20,
                contrast=0.20,
                saturation=0.15,
                hue=0.04,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return {"train": train_transform, "val": eval_transform, "test": eval_transform}


class BloodCellDataset(Dataset):
    """PyTorch Dataset backed by image file paths and canonical integer labels."""

    def __init__(
        self,
        samples: Sequence[Tuple[Path, int]],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.samples: List[Tuple[Path, int]] = list(samples)
        self.transform = transform
        self.targets: List[int] = [label for _, label in self.samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            tensor = self.transform(rgb_img)
        else:
            tensor = transforms.ToTensor()(rgb_img)
        return tensor, label


def _extract_image_bytes(image_cell: object) -> Optional[bytes]:
    """Extract raw image bytes from Hugging Face parquet image struct or raw bytes."""
    if isinstance(image_cell, dict):
        raw_bytes = image_cell.get("bytes")
        if raw_bytes is not None:
            return bytes(raw_bytes)
        path_val = image_cell.get("path")
        if path_val and Path(path_val).is_file():
            return Path(path_val).read_bytes()
    elif isinstance(image_cell, (bytes, bytearray, memoryview)):
        return bytes(image_cell)
    return None


def download_from_huggingface(
    raw_dir: Path = RAW_DATA_DIR,
    repo_id: str = HF_DATASET_REPO,
    max_shards: Optional[int] = None,
    max_images: Optional[int] = None,
    image_size: int = IMAGE_SIZE,
) -> Path:
    """
    Download real C-NMC 2019 blood cancer images from Hugging Face parquet shards
    and materialize them under `raw_dir/{normal,leukemic}` as resized PNGs.
    """
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Hugging Face download requires `huggingface_hub` and `pyarrow`. "
            "Install them via `pip install huggingface_hub pyarrow`."
        ) from exc

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    for cls_name in CLASS_NAMES:
        (raw_dir / cls_name).mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Listing dataset shards in Hugging Face repo: {repo_id}")
    all_files = sorted(
        f for f in list_repo_files(repo_id, repo_type="dataset") if f.endswith(".parquet")
    )
    if not all_files:
        raise RuntimeError(f"No parquet shards found in Hugging Face repo '{repo_id}'.")

    selected_shards = all_files[:max_shards] if max_shards else all_files
    print(f"[INFO] Using {len(selected_shards)}/{len(all_files)} parquet shard(s).")

    saved_counts = {cls_name: 0 for cls_name in CLASS_NAMES}
    total_saved = 0

    for shard_idx, shard_rel_path in enumerate(selected_shards):
        if max_images is not None and total_saved >= max_images:
            break

        print(f"[INFO] Downloading shard {shard_idx + 1}/{len(selected_shards)}: {shard_rel_path}")
        local_parquet = hf_hub_download(
            repo_id=repo_id,
            filename=shard_rel_path,
            repo_type="dataset",
        )
        table = pq.read_table(local_parquet)
        columns = set(table.column_names)

        # Read rows iteratively to keep memory usage bounded
        batch_reader = pq.ParquetFile(local_parquet).iter_batches(batch_size=256)
        for batch in tqdm(batch_reader, desc=f"Extracting {Path(shard_rel_path).name}"):
            data = batch.to_pydict()
            num_rows = len(next(iter(data.values()))) if data else 0

            for row_idx in range(num_rows):
                if max_images is not None and total_saved >= max_images:
                    break

                raw_lbl = None
                for col in ("class_label", "label"):
                    if col in columns and data[col][row_idx] is not None:
                        raw_lbl = data[col][row_idx]
                        canonical = normalize_class_label(raw_lbl)
                        if canonical is not None:
                            break
                else:
                    canonical = None

                if canonical is None:
                    continue

                img_bytes = _extract_image_bytes(data["image"][row_idx])
                if not img_bytes:
                    continue

                orig_name = (
                    data["original_image_name"][row_idx]
                    if "original_image_name" in columns and data["original_image_name"][row_idx]
                    else f"cnmc_{shard_idx}_{total_saved}.png"
                )
                stem = Path(str(orig_name)).stem
                out_path = raw_dir / canonical / f"{stem}_{total_saved:06d}.png"

                with Image.open(io.BytesIO(img_bytes)) as img:
                    rgb = img.convert("RGB").resize(
                        (image_size, image_size), Image.Resampling.LANCZOS
                    )
                    rgb.save(out_path, format="PNG")

                saved_counts[canonical] += 1
                total_saved += 1

    print(f"[INFO] Extracted {total_saved} images into {raw_dir}: {saved_counts}")
    return raw_dir


def download_from_kaggle(
    raw_dir: Path = RAW_DATA_DIR,
    dataset_slug: str = KAGGLE_DATASET_SLUG,
) -> Path:
    """
    Download and unzip the C-NMC Leukemia dataset from Kaggle using the Kaggle API.
    Requires `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY` env vars.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)

    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe:
        cmd = [
            kaggle_exe,
            "datasets",
            "download",
            "-d",
            dataset_slug,
            "-p",
            str(raw_dir),
            "--unzip",
        ]
        print(f"[INFO] Running Kaggle CLI: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        return raw_dir

    try:
        import kaggle  # type: ignore

        print(f"[INFO] Downloading Kaggle dataset via Python API: {dataset_slug}")
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(dataset_slug, path=str(raw_dir), unzip=True)
        return raw_dir
    except ImportError as exc:
        raise RuntimeError(
            "Kaggle CLI/package not found. Install with `pip install kaggle` and configure "
            "`~/.kaggle/kaggle.json`, or use `--source huggingface` (no API key required)."
        ) from exc


def discover_images_from_dir(root_dir: Path) -> List[Tuple[Path, int]]:
    """
    Recursively discover labeled blood cell images under `root_dir`.
    Infers class label from parent directory names (`all`, `hem`, `normal`, `leukemic`, etc.)
    or filename tokens (`_all`, `_hem`).
    """
    if not root_dir.exists():
        return []

    discovered: List[Tuple[Path, int]] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue

        canonical = None
        for part in reversed(path.relative_to(root_dir).parts[:-1]):
            canonical = normalize_class_label(part)
            if canonical is not None:
                break

        if canonical is None:
            stem_lower = path.stem.lower()
            if "_all" in stem_lower or "cancer" in stem_lower or "leukem" in stem_lower:
                canonical = "leukemic"
            elif "_hem" in stem_lower or "healthy" in stem_lower or "normal" in stem_lower:
                canonical = "normal"

        if canonical is not None:
            discovered.append((path, CLASS_TO_IDX[canonical]))

    return discovered


def _clear_processed_splits(processed_dir: Path) -> None:
    """Remove existing split folders to prevent stale images from accumulating."""
    for split in ("train", "val", "test"):
        split_dir = processed_dir / split
        if split_dir.exists():
            shutil.rmtree(split_dir)


def prepare_splits(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    train_ratio: float = DEFAULT_TRAIN_SPLIT,
    val_ratio: float = DEFAULT_VAL_SPLIT,
    test_ratio: float = DEFAULT_TEST_SPLIT,
    image_size: int = IMAGE_SIZE,
    seed: int = RANDOM_SEED,
    samples_dir: Path = SAMPLES_DIR,
    samples_per_class: int = 5,
) -> Dict[str, Dict[str, int]]:
    """
    Stratified split of discovered images into `processed_dir/{train,val,test}/{normal,leukemic}`,
    resizing every image to `(image_size, image_size)` RGB PNGs.
    Also exports a small set of test images into `samples/` for Streamlit demo use.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-4):
        raise ValueError(
            f"Split ratios must sum to 1.0 (got {train_ratio} + {val_ratio} + {test_ratio} = {total_ratio})."
        )

    samples = discover_images_from_dir(raw_dir)
    if not samples:
        raise FileNotFoundError(
            f"No labeled blood cell images found under '{raw_dir}'. "
            "Run dataset download first or point `--raw-dir` to your extracted dataset."
        )

    paths = [p for p, _ in samples]
    labels = [lbl for _, lbl in samples]

    if test_ratio > 0:
        train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
            paths,
            labels,
            test_size=test_ratio,
            stratify=labels,
            random_state=seed,
        )
    else:
        train_val_paths, test_paths = paths, []
        train_val_labels, test_labels = labels, []

    if val_ratio > 0:
        relative_val_ratio = val_ratio / (train_ratio + val_ratio)
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_val_paths,
            train_val_labels,
            test_size=relative_val_ratio,
            stratify=train_val_labels,
            random_state=seed,
        )
    else:
        train_paths, val_paths = train_val_paths, []
        train_labels, val_labels = train_val_labels, []

    split_map = {
        "train": list(zip(train_paths, train_labels)),
        "val": list(zip(val_paths, val_labels)),
        "test": list(zip(test_paths, test_labels)),
    }

    _clear_processed_splits(processed_dir)
    summary: Dict[str, Dict[str, int]] = {}

    for split_name, items in split_map.items():
        if not items:
            continue
        summary[split_name] = {cls_name: 0 for cls_name in CLASS_NAMES}
        for cls_name in CLASS_NAMES:
            (processed_dir / split_name / cls_name).mkdir(parents=True, exist_ok=True)

        for idx, (src_path, label_idx) in enumerate(
            tqdm(items, desc=f"Preparing {split_name} split ({len(items)} images)")
        ):
            cls_name = CLASS_NAMES[label_idx]
            dst_path = processed_dir / split_name / cls_name / f"{cls_name}_{idx:06d}.png"
            with Image.open(src_path) as img:
                rgb = img.convert("RGB")
                if rgb.size != (image_size, image_size):
                    rgb = rgb.resize((image_size, image_size), Image.Resampling.LANCZOS)
                rgb.save(dst_path, format="PNG")
            summary[split_name][cls_name] += 1

    # Copy balanced demo samples from test (or val) split for immediate Streamlit inspection
    sample_source_split = "test" if (processed_dir / "test").exists() else "val"
    if (processed_dir / sample_source_split).exists():
        if samples_dir.exists():
            shutil.rmtree(samples_dir)
        samples_dir.mkdir(parents=True, exist_ok=True)
        for cls_name in CLASS_NAMES:
            candidates = sorted((processed_dir / sample_source_split / cls_name).glob("*.png"))
            for i, cand in enumerate(candidates[:samples_per_class]):
                shutil.copy2(cand, samples_dir / f"{cls_name}_sample_{i + 1}.png")

    print("[INFO] Split preparation complete:")
    for split_name, counts in summary.items():
        print(f"  - {split_name}: {counts} (total={sum(counts.values())})")
    return summary


def create_dataloaders_from_splits(
    processed_dir: Path = PROCESSED_DATA_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Build PyTorch DataLoaders from existing `processed_dir/{train,val,test}` folders."""
    tfms = get_transforms(image_size=image_size)
    loaders: Dict[str, Optional[DataLoader]] = {}

    for split_name in ("train", "val", "test"):
        split_dir = processed_dir / split_name
        if not split_dir.exists():
            loaders[split_name] = None
            continue
        samples = discover_images_from_dir(split_dir)
        if not samples:
            loaders[split_name] = None
            continue
        ds = BloodCellDataset(samples, transform=tfms[split_name])
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    if loaders["train"] is None or loaders["val"] is None:
        raise FileNotFoundError(
            f"Expected populated 'train' and 'val' folders inside '{processed_dir}'."
        )
    return loaders["train"], loaders["val"], loaders.get("test")


def create_dynamic_split_dataloaders(
    data_dir: Path = PROCESSED_DATA_DIR,
    val_ratio: float = DYNAMIC_VAL_RATIO,
    batch_size: int = DEFAULT_BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    seed: int = RANDOM_SEED,
    num_workers: int = 0,
    exclude_test_folder: bool = True,
) -> Tuple[DataLoader, DataLoader, List[int], List[int]]:
    """
    Dynamically pool labeled images under `data_dir` and perform a stratified
    train/validation split (default: 80% train, 20% validation).
    """
    all_samples = discover_images_from_dir(data_dir)
    if exclude_test_folder:
        test_root = (data_dir / "test").resolve()
        all_samples = [
            (p, lbl) for p, lbl in all_samples if test_root not in p.resolve().parents
        ]

    if not all_samples:
        raise FileNotFoundError(
            f"No labeled images found under '{data_dir}'. Run `python dataset_loader.py` first."
        )

    paths = [p for p, _ in all_samples]
    labels = [lbl for _, lbl in all_samples]

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths,
        labels,
        test_size=val_ratio,
        stratify=labels,
        random_state=seed,
    )

    tfms = get_transforms(image_size=image_size)
    train_ds = BloodCellDataset(list(zip(train_paths, train_labels)), transform=tfms["train"])
    val_ds = BloodCellDataset(list(zip(val_paths, val_labels)), transform=tfms["val"])

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, train_labels, val_labels


def ensure_dataset_ready(
    source: str = "auto",
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    max_shards: Optional[int] = None,
    max_images: Optional[int] = None,
    train_ratio: float = DEFAULT_TRAIN_SPLIT,
    val_ratio: float = DEFAULT_VAL_SPLIT,
    test_ratio: float = DEFAULT_TEST_SPLIT,
    force_download: bool = False,
) -> Dict[str, Dict[str, int]]:
    """
    Orchestrate dataset download (if needed) and preprocessing into train/val/test folders.
    `auto` checks existing local raw images first, then tries Hugging Face, then Kaggle.
    """
    existing_raw = discover_images_from_dir(raw_dir) if not force_download else []

    if not existing_raw:
        if source == "local":
            raise FileNotFoundError(
                f"No images found in '{raw_dir}' with --source local."
            )
        if source in ("auto", "huggingface"):
            try:
                download_from_huggingface(
                    raw_dir=raw_dir,
                    max_shards=max_shards,
                    max_images=max_images,
                )
            except Exception as hf_err:
                if source == "huggingface":
                    raise
                print(f"[WARN] Hugging Face download failed ({hf_err}); falling back to Kaggle...")
                download_from_kaggle(raw_dir=raw_dir)
        elif source == "kaggle":
            download_from_kaggle(raw_dir=raw_dir)
        else:
            raise ValueError(f"Unsupported dataset source: {source}")
    else:
        print(f"[INFO] Found {len(existing_raw)} existing raw images in {raw_dir}. Skipping download.")

    return prepare_splits(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download & preprocess real C-NMC 2019 Blood Cancer (ALL) microscopy dataset."
    )
    parser.add_argument(
        "--source",
        choices=["auto", "huggingface", "kaggle", "local"],
        default="auto",
        help="Dataset acquisition source (default: auto -> local cache, then Hugging Face, then Kaggle).",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Directory to store/read raw downloaded images.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Output directory for resized train/val/test splits.",
    )
    parser.add_argument(
        "--shards",
        type=int,
        default=None,
        help="Optional cap on Hugging Face parquet shards (13 total = 10,661 images; 6 shards ≈ 4,900 images).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional cap on total extracted images (useful for quick local experiments).",
    )
    parser.add_argument("--train-ratio", type=float, default=DEFAULT_TRAIN_SPLIT)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_VAL_SPLIT)
    parser.add_argument("--test-ratio", type=float, default=DEFAULT_TEST_SPLIT)
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download even if raw images already exist locally.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


if __name__ == "__main__":
    args = parse_args()
    try:
        ensure_dataset_ready(
            source=args.source,
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            max_shards=args.shards,
            max_images=args.max_images,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            force_download=args.force_download,
        )
    except Exception as err:
        print(f"[ERROR] Dataset preparation failed: {err}", file=sys.stderr)
        sys.exit(1)

