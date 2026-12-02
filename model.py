"""
Transfer Learning Architecture, Checkpoint Loading, Inference, and Grad-CAM Explainability
for Blood Cancer (Normal vs. Leukemic ALL Blast) Classification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from config import (
    CLASS_DISPLAY_NAMES,
    CLASS_NAMES,
    DEFAULT_ARCH,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


SUPPORTED_ARCHITECTURES = ("resnet18", "efficientnet_b0")


def build_model(
    arch: str = DEFAULT_ARCH,
    num_classes: int = len(CLASS_NAMES),
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """
    Build a PyTorch Transfer Learning model (`resnet18` or `efficientnet_b0`)
    for microscopic blood cell classification.
    """
    arch_key = arch.strip().lower()
    if arch_key == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch_key == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Unsupported architecture '{arch}'. Choose from {SUPPORTED_ARCHITECTURES}."
    )


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the final spatial convolutional layer for Grad-CAM attribution."""
    arch_key = arch.strip().lower()
    if arch_key == "resnet18":
        return model.layer4[-1]
    if arch_key == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) using forward/backward hooks.
    Highlights the morphological regions (nucleus/cytoplasm) driving the prediction.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles = [
            target_layer.register_forward_hook(self._forward_hook),
            target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(
        self, _module: nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        self._activations = output.detach()

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_input: Tuple[Optional[torch.Tensor], ...],
        grad_output: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_output and grad_output[0] is not None:
            self._gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Compute normalized [0, 1] Grad-CAM heatmap matching input spatial dimensions
        along with raw logits.
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Ensure gradient tracking works even if caller runs under inference/no_grad contexts
        with torch.enable_grad():
            inp = input_tensor.clone().detach().requires_grad_(True)
            logits = self.model(inp)
            if target_class is None:
                target_class = int(torch.argmax(logits, dim=1).item())
            score = logits[0, target_class]
            score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

        # Global average pooling over spatial dimensions -> channel weights
        weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self._activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), logits.detach()


def render_gradcam_visuals(
    original_rgb: Image.Image,
    cam_map: np.ndarray,
    alpha: float = 0.45,
    image_size: int = IMAGE_SIZE,
) -> Tuple[Image.Image, Image.Image]:
    """
    Convert a [0, 1] Grad-CAM heatmap into:
    1) Colored heatmap PIL image
    2) Alpha-blended overlay PIL image over the resized original cell image
    """
    base_rgb = original_rgb.convert("RGB").resize(
        (image_size, image_size), Image.Resampling.LANCZOS
    )
    base_np = np.asarray(base_rgb, dtype=np.float32) / 255.0

    colormap = matplotlib.colormaps["jet"]
    heatmap_rgba = colormap(np.clip(cam_map, 0.0, 1.0))
    heatmap_rgb = heatmap_rgba[..., :3].astype(np.float32)

    blended = np.clip((1.0 - alpha) * base_np + alpha * heatmap_rgb, 0.0, 1.0)
    heatmap_img = Image.fromarray((heatmap_rgb * 255.0).astype(np.uint8))
    overlay_img = Image.fromarray((blended * 255.0).astype(np.uint8))
    return heatmap_img, overlay_img


def load_checkpoint(
    checkpoint_path: Path,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict]:
    """Load trained blood cancer checkpoint and return `(eval_model, metadata)`."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", DEFAULT_ARCH)
    class_names = ckpt.get("class_names", CLASS_NAMES)
    dropout = ckpt.get("dropout", 0.3)

    model = build_model(
        arch=arch,
        num_classes=len(class_names),
        pretrained=False,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def preprocess_pil_for_inference(
    image: Image.Image,
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Resize and ImageNet-normalize a single PIL image into a `(1, 3, H, W)` tensor."""
    rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    norm = (arr - mean) / std
    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


def predict_with_gradcam(
    model: nn.Module,
    image: Image.Image,
    arch: str = DEFAULT_ARCH,
    class_names: Tuple[str, ...] | list[str] = CLASS_NAMES,
    image_size: int = IMAGE_SIZE,
    device: Optional[torch.device] = None,
    gradcam_alpha: float = 0.45,
    gradcam_target_idx: Optional[int] = None,
) -> Dict:
    """
    Run single-image inference and compute Grad-CAM heatmap + overlay.
    Returns class probabilities, predicted label, confidence, and visualization images.
    """
    if device is None:
        device = next(model.parameters()).device

    input_tensor = preprocess_pil_for_inference(image, image_size=image_size).to(device)
    target_layer = get_gradcam_target_layer(model, arch=arch)
    cam = GradCAM(model, target_layer)
    try:
        cam_map, logits = cam.generate(input_tensor, target_class=gradcam_target_idx)
    finally:
        cam.remove_hooks()

    probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_idx = int(np.argmax(probs))
    pred_key = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    heatmap_img, overlay_img = render_gradcam_visuals(
        image,
        cam_map=cam_map,
        alpha=gradcam_alpha,
        image_size=image_size,
    )

    prob_dict = {
        name: float(probs[i]) for i, name in enumerate(class_names)
    }

    return {
        "predicted_idx": pred_idx,
        "predicted_class": pred_key,
        "predicted_display": CLASS_DISPLAY_NAMES.get(pred_key, pred_key.title()),
        "confidence": confidence,
        "probabilities": prob_dict,
        "heatmap_image": heatmap_img,
        "overlay_image": overlay_img,
        "cam_map": cam_map,
    }

