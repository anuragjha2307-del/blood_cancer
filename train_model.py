"""
Model Training, Dynamic 80/20 Splitting, Evaluation, and Visualization Script
for Blood Cancer (Normal vs. Leukemic ALL Blast) Classification.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    DEFAULT_ARCH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_WEIGHT_DECAY,
    DYNAMIC_VAL_RATIO,
    IMAGE_SIZE,
    METRICS_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    TRAINING_CURVES_PATH,
)
from dataset_loader import (
    create_dataloaders_from_splits,
    create_dynamic_split_dataloaders,
    ensure_dataset_ready,
)
from model import SUPPORTED_ARCHITECTURES, build_model


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_class_weights(labels: List[int], num_classes: int = 2) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights to handle class imbalance."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    total = float(counts.sum())
    weights = total / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        correct += int((preds == labels).sum().item())
        total += batch_size

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict:
    model.eval()
    running_loss = 0.0
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs_pos: List[float] = []

    for images, labels in tqdm(loader, desc="Val", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        running_loss += loss.item() * labels.size(0)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs_pos.extend(probs[:, 1].cpu().tolist())

    total = max(len(all_labels), 1)
    avg_loss = running_loss / total
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    recall = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_leukemic = f1_score(all_labels, all_preds, pos_label=1, zero_division=0)

    try:
        roc_auc = float(roc_auc_score(all_labels, all_probs_pos))
    except ValueError:
        roc_auc = 0.0

    return {
        "loss": float(avg_loss),
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_macro": float(f1_macro),
        "f1_leukemic": float(f1_leukemic),
        "roc_auc": roc_auc,
        "labels": all_labels,
        "preds": all_preds,
        "probs_pos": all_probs_pos,
    }


def save_training_curves(history: Dict[str, List[float]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.set_style("whitegrid")

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss", linewidth=2)
    axes[0].set_title("Training vs. Validation Loss", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], marker="s", label="Val Accuracy", linewidth=2)
    axes[1].plot(epochs, history["val_f1"], marker="^", linestyle="--", label="Val Macro F1", linewidth=2)
    axes[1].set_title("Accuracy & F1-Score Curves", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    out_path: Path,
) -> List[List[int]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    display_labels = [CLASS_DISPLAY_NAMES.get(c, c.title()) for c in class_names]

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=display_labels,
        yticklabels=display_labels,
        cbar=True,
        square=True,
        linewidths=0.8,
        linecolor="#e2e8f0",
        ax=ax,
    )
    ax.set_title("Validation Confusion Matrix", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return cm.tolist()


def run_training(
    data_dir: Path = PROCESSED_DATA_DIR,
    arch: str = DEFAULT_ARCH,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    val_ratio: float = DYNAMIC_VAL_RATIO,
    use_existing_splits: bool = False,
    pretrained: bool = True,
    model_path: Path = MODEL_PATH,
    output_dir: Path = OUTPUT_DIR,
    seed: int = RANDOM_SEED,
    num_workers: int = 0,
) -> Dict:
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device} | Architecture: {arch} | Pretrained: {pretrained}")

    if use_existing_splits:
        train_loader, val_loader, test_loader = create_dataloaders_from_splits(
            processed_dir=data_dir,
            batch_size=batch_size,
            image_size=IMAGE_SIZE,
            num_workers=num_workers,
        )
        train_labels = train_loader.dataset.targets  # type: ignore[attr-defined]
        val_labels = val_loader.dataset.targets  # type: ignore[attr-defined]
        split_mode = "pre_split_folders"
    else:
        train_loader, val_loader, train_labels, val_labels = create_dynamic_split_dataloaders(
            data_dir=data_dir,
            val_ratio=val_ratio,
            batch_size=batch_size,
            image_size=IMAGE_SIZE,
            seed=seed,
            num_workers=num_workers,
        )
        test_loader = None
        split_mode = f"dynamic_stratified_{int((1 - val_ratio) * 100)}_{int(val_ratio * 100)}"

    print(
        f"[INFO] Split mode: {split_mode} | "
        f"Train samples: {len(train_labels)} | Val samples: {len(val_labels)}"
    )

    class_weights = compute_class_weights(train_labels, num_classes=len(CLASS_NAMES)).to(device)
    print(f"[INFO] Class weights ({CLASS_NAMES}): {class_weights.cpu().tolist()}")

    model = build_model(
        arch=arch,
        num_classes=len(CLASS_NAMES),
        pretrained=pretrained,
        dropout=0.3,
    ).to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
    }

    best_f1 = -1.0
    best_acc = 0.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    start_time = time.time()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate_model(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1_macro"])

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['accuracy']:.4f} "
            f"F1: {val_metrics['f1_macro']:.4f} AUC: {val_metrics['roc_auc']:.4f}"
        )

        if val_metrics["f1_macro"] > best_f1 or (
            np.isclose(val_metrics["f1_macro"], best_f1) and val_metrics["accuracy"] > best_acc
        ):
            best_f1 = val_metrics["f1_macro"]
            best_acc = val_metrics["accuracy"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    elapsed = time.time() - start_time
    print(f"[INFO] Training finished in {elapsed:.1f}s. Best epoch: {best_epoch} (Val F1={best_f1:.4f})")

    # Restore best weights and compute final validation report
    model.load_state_dict(best_state)
    final_val = evaluate_model(model, val_loader, criterion, device)

    report_text = classification_report(
        final_val["labels"],
        final_val["preds"],
        target_names=[CLASS_DISPLAY_NAMES[c] for c in CLASS_NAMES],
        digits=4,
        zero_division=0,
    )
    print("\n[INFO] Final Validation Classification Report:\n" + report_text)

    curves_path = output_dir / TRAINING_CURVES_PATH.name
    cm_path = output_dir / CONFUSION_MATRIX_PATH.name
    metrics_path = output_dir / METRICS_PATH.name

    save_training_curves(history, curves_path)
    cm_matrix = save_confusion_matrix_plot(
        final_val["labels"],
        final_val["preds"],
        CLASS_NAMES,
        cm_path,
    )

    metrics_payload = {
        "architecture": arch,
        "split_mode": split_mode,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_samples": len(train_labels),
        "val_samples": len(val_labels),
        "training_seconds": round(elapsed, 2),
        "accuracy": round(final_val["accuracy"], 4),
        "precision": round(final_val["precision"], 4),
        "recall": round(final_val["recall"], 4),
        "f1_macro": round(final_val["f1_macro"], 4),
        "f1_leukemic": round(final_val["f1_leukemic"], 4),
        "roc_auc": round(final_val["roc_auc"], 4),
        "val_loss": round(final_val["loss"], 4),
        "confusion_matrix": cm_matrix,
        "class_names": CLASS_NAMES,
        "history": history,
    }

    # Optional holdout test evaluation when using pre-split folders
    if test_loader is not None:
        test_metrics = evaluate_model(model, test_loader, criterion, device)
        metrics_payload["test_accuracy"] = round(test_metrics["accuracy"], 4)
        metrics_payload["test_f1_macro"] = round(test_metrics["f1_macro"], 4)
        metrics_payload["test_roc_auc"] = round(test_metrics["roc_auc"], 4)
        print(
            f"[INFO] Holdout Test Metrics -> "
            f"Acc: {test_metrics['accuracy']:.4f}, F1: {test_metrics['f1_macro']:.4f}, "
            f"AUC: {test_metrics['roc_auc']:.4f}"
        )

    checkpoint = {
        "arch": arch,
        "model_state_dict": best_state,
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "dropout": 0.3,
        "best_epoch": best_epoch,
        "metrics": {
            "accuracy": metrics_payload["accuracy"],
            "precision": metrics_payload["precision"],
            "recall": metrics_payload["recall"],
            "f1_macro": metrics_payload["f1_macro"],
            "roc_auc": metrics_payload["roc_auc"],
        },
    }
    torch.save(checkpoint, model_path)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"[INFO] Saved best model checkpoint -> {model_path}")
    print(f"[INFO] Saved plots & metrics -> {output_dir}")
    return metrics_payload


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Transfer Learning Blood Cancer (ALL Leukemia) Classifier."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Path to preprocessed dataset directory.",
    )
    parser.add_argument(
        "--arch",
        choices=list(SUPPORTED_ARCHITECTURES),
        default=DEFAULT_ARCH,
        help="Transfer learning backbone architecture.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DYNAMIC_VAL_RATIO,
        help="Validation split fraction for dynamic stratified splitting (default: 0.20 = 80/20).",
    )
    parser.add_argument(
        "--use-existing-splits",
        action="store_true",
        help="Use existing `train/` and `val/` subfolders instead of dynamic 80/20 splitting.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize backbone without downloading ImageNet pretrained weights.",
    )
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Automatically download and preprocess C-NMC 2019 if data-dir is missing.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


if __name__ == "__main__":
    args = parse_args()
    try:
        if args.auto_download and not args.data_dir.exists():
            ensure_dataset_ready(processed_dir=args.data_dir)
        run_training(
            data_dir=args.data_dir,
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            val_ratio=args.val_ratio,
            use_existing_splits=args.use_existing_splits,
            pretrained=not args.no_pretrained,
            model_path=args.model_path,
            output_dir=args.output_dir,
            seed=args.seed,
            num_workers=args.num_workers,
        )
    except Exception as err:
        print(f"[ERROR] Training failed: {err}", file=sys.stderr)
        sys.exit(1)

