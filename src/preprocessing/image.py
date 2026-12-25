"""Image preprocessing pipelines across mammography, ultrasound, MRI, and histopathology."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image, ImageOps

from src.utils.exceptions import DatasetError

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def letterbox_image(
    pil_img: Image.Image,
    target_size: Tuple[int, int] = (224, 224),
    color_space: str = "RGB",
    pad_color: int = 0,
    interpolation: Image.Resampling = Image.Resampling.BILINEAR,
) -> Tuple[Image.Image, Tuple[int, int], float]:
    """Resize preserving aspect ratio and pad symmetrically to target_size."""
    if color_space == "RGB":
        img_conv = pil_img.convert("RGB")
        pad_val: Union[int, Tuple[int, int, int]] = (pad_color, pad_color, pad_color)
    else:
        img_conv = pil_img.convert("L")
        pad_val = pad_color

    orig_w, orig_h = img_conv.size
    target_w, target_h = target_size
    scale = min(target_w / max(1, orig_w), target_h / max(1, orig_h))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = img_conv.resize((new_w, new_h), interpolation)
    canvas = Image.new(color_space, (target_w, target_h), pad_val)
    canvas.paste(resized, ((target_w - new_w) // 2, (target_h - new_h) // 2))
    return canvas, (orig_w, orig_h), scale


def preprocess_image_tensor(
    image_path: Union[str, Path],
    target_size: Tuple[int, int] = (224, 224),
    channels: int = 1,
    normalize_imagenet: bool = False,
) -> torch.Tensor:
    """Load an image file and convert it to a normalized PyTorch CHW float32 tensor."""
    path = Path(image_path)
    if not path.exists():
        raise DatasetError(f"Image file does not exist: {path}")

    with Image.open(path) as img:
        img_t = ImageOps.exif_transpose(img) or img
        color_space = "RGB" if channels == 3 else "L"
        padded, _, _ = letterbox_image(img_t, target_size=target_size, color_space=color_space)
        arr = np.asarray(padded, dtype=np.float32) / 255.0

    if channels == 3:
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if normalize_imagenet:
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        else:
            arr = (arr - 0.5) / 0.5
        tensor_arr = np.transpose(arr, (2, 0, 1))
    else:
        if arr.ndim == 3:
            arr = arr[..., 0]
        arr = (arr - 0.5) / 0.5
        tensor_arr = arr[np.newaxis, :, :]

    return torch.from_numpy(np.ascontiguousarray(tensor_arr, dtype=np.float32))


def preprocess_mammography_tensor(
    image_path: Union[str, Path], target_size: Sequence[int] = (224, 224)
) -> torch.Tensor:
    """Preprocess mammography scan into single-channel float32 tensor."""
    return preprocess_image_tensor(image_path, target_size=(int(target_size[0]), int(target_size[1])), channels=1)


def preprocess_ultrasound_tensor(
    image_path: Union[str, Path], target_size: Sequence[int] = (224, 224)
) -> torch.Tensor:
    """Preprocess ultrasound B-mode scan into single-channel float32 tensor."""
    return preprocess_image_tensor(image_path, target_size=(int(target_size[0]), int(target_size[1])), channels=1)


def preprocess_mri_tensor(
    image_path: Union[str, Path], target_size: Sequence[int] = (224, 224)
) -> torch.Tensor:
    """Preprocess DCE-MRI slice into single-channel float32 tensor."""
    return preprocess_image_tensor(image_path, target_size=(int(target_size[0]), int(target_size[1])), channels=1)


def preprocess_histopathology_tensor(
    image_path: Union[str, Path], target_size: Sequence[int] = (224, 224)
) -> torch.Tensor:
    """Preprocess H&E histopathology tile into ImageNet-normalized 3-channel float32 tensor."""
    return preprocess_image_tensor(
        image_path,
        target_size=(int(target_size[0]), int(target_size[1])),
        channels=3,
        normalize_imagenet=True,
    )


def preprocess_mask_tensor(
    mask_path: Union[str, Path],
    target_size: Sequence[int] = (224, 224),
) -> torch.Tensor:
    """Preprocess a binary segmentation ground-truth mask via nearest-neighbor letterboxing."""
    path = Path(mask_path)
    if not path.exists():
        raise DatasetError(f"Mask file does not exist: {path}")
    size_tuple = (int(target_size[0]), int(target_size[1]))
    with Image.open(path) as img:
        img_t = ImageOps.exif_transpose(img) or img
        padded, _, _ = letterbox_image(
            img_t,
            target_size=size_tuple,
            color_space="L",
            interpolation=Image.Resampling.NEAREST,
        )
        arr = (np.asarray(padded, dtype=np.float32) > 127.0).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr[np.newaxis, :, :], dtype=np.float32))


def augment_image_tensor(
    tensor: torch.Tensor,
    seed: Optional[int] = None,
    flip_prob: float = 0.5,
    contrast_range: tuple[float, float] = (0.9, 1.1),
    brightness_delta: float = 0.05,
) -> torch.Tensor:
    """Apply deterministic train-only spatial flip and mild intensity jitter to a CHW tensor."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D CHW image tensor for augmentation, got shape {tuple(tensor.shape)}")
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(int(seed))
    out = tensor.clone()
    if float(torch.rand(1, generator=gen).item()) < flip_prob:
        out = torch.flip(out, dims=[2])
    c_low, c_high = float(contrast_range[0]), float(contrast_range[1])
    contrast = c_low + (c_high - c_low) * float(torch.rand(1, generator=gen).item())
    shift = (2.0 * float(torch.rand(1, generator=gen).item()) - 1.0) * float(brightness_delta)
    return out * contrast + shift


def preprocess_modality_image(
    image_path: Union[str, Path],
    modality: str,
    config: Optional[Dict[str, Any]] = None,
    augment: bool = False,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Config-driven preprocessing wrapper across all 4 imaging modalities (optional train-only augmentation)."""
    mod_key = modality.lower()
    targets = (config or {}).get("preprocessing", {}).get("image_targets", {})
    spec = targets.get(mod_key, {})
    size = spec.get("size", [224, 224])
    channels = int(spec.get("channels", 3 if mod_key == "histopathology" else 1))
    norm_mode = str(spec.get("normalization", "imagenet" if mod_key == "histopathology" else "zero_one_centered"))
    tensor = preprocess_image_tensor(
        image_path=image_path,
        target_size=(int(size[0]), int(size[1])),
        channels=channels,
        normalize_imagenet=(norm_mode == "imagenet"),
    )
    if augment:
        tensor = augment_image_tensor(tensor, seed=seed)
    return tensor
