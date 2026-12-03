from __future__ import annotations

import base64
import csv
import html
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError
from scipy import ndimage


IMAGE_HEIGHT = 128
IMAGE_WIDTH = 800
TOTAL_PIXELS = IMAGE_HEIGHT * IMAGE_WIDTH
PIXEL_MEAN = 0.3470
PIXEL_STD = 0.1884

CLASS_NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
CLASS_LABELS = ["Defect A", "Defect B", "Defect C", "Defect D"]
CLASS_COLORS_HEX = ["#ff5d73", "#ffba49", "#41d6ae", "#6ea8fe"]
CLASS_COLORS_RGB = np.array(
    [
        [255, 93, 115],
        [255, 186, 73],
        [65, 214, 174],
        [110, 168, 254],
    ],
    dtype=np.float32,
)

CLASS_METADATA: dict[str, dict[str, str]] = {
    "defect_a": {
        "title": "Defect A",
        "morphology": "Fine pitting & localized micro-scratches",
        "train_share": "9.49% (1,081 images)",
        "median_area": "247 px (~0.24% strip)",
        "notes": "Small, subtle texture disruptions; most sensitive to high area filters.",
    },
    "defect_b": {
        "title": "Defect B",
        "morphology": "Rare vertical cracks & craze lines",
        "train_share": "2.75% (313 images)",
        "median_area": "553 px (~0.54% strip)",
        "notes": "Rarest class (13:1 imbalance vs Defect C); 63 validation samples.",
    },
    "defect_c": {
        "title": "Defect C",
        "morphology": "Rolled-in scale, patchy corrosion & streaks",
        "train_share": "35.99% (4,100 images)",
        "median_area": "1,103 px (~1.08% strip)",
        "notes": "Most frequent defect; often co-occurs with Defect D (705 images).",
    },
    "defect_d": {
        "title": "Defect D",
        "morphology": "Broad surface abrasion & rolled patches",
        "train_share": "14.98% (1,707 images)",
        "median_area": "2,867 px (~2.80% strip)",
        "notes": "Largest median footprint; highest single-class Dice consistency.",
    },
}

THRESHOLD_PRESETS: dict[str, dict[str, Any]] = {
    "Standard Baseline (0.50 / Gate 0.50)": {
        "thresholds": (0.50, 0.50, 0.50, 0.50),
        "gates": (0.50, 0.50, 0.50, 0.50),
        "min_areas": (0, 0, 0, 0),
        "description": "Default balanced operating point matching the validation benchmark table.",
    },
    "High Sensitivity / Recall (0.35 / Gate 0.10)": {
        "thresholds": (0.35, 0.35, 0.35, 0.35),
        "gates": (0.10, 0.10, 0.10, 0.10),
        "min_areas": (40, 40, 60, 120),
        "description": "Lower cutoffs to surface faint or rare defects (Defect A/B) for human review.",
    },
    "Conservative QA (0.65 / Gate 0.60)": {
        "thresholds": (0.65, 0.65, 0.65, 0.65),
        "gates": (0.60, 0.60, 0.60, 0.60),
        "min_areas": (100, 150, 150, 300),
        "description": "Suppresses low-confidence speckles and prioritizes clean-strip precision.",
    },
    "Report Ensemble-Tuned Profile": {
        "thresholds": (0.40, 0.50, 0.35, 0.30),
        "gates": (0.10, 0.05, 0.00, 0.00),
        "min_areas": (80, 150, 100, 300),
        "description": "Per-class values from Table 7 of the report (originally tuned for MiT-B4 + MiT-B2).",
    },
}

REPORT_TABLES = {
    "model_comparison": [
        {
            "Model": "All-Empty Floor",
            "Score": 0.3000,
            "FG Dice": 0.0000,
            "FP Score": 1.0000,
            "Empty Acc": 1.0000,
            "Image Acc": 0.8419,
            "Macro F1": 0.0000,
            "Params (M)": 0.0,
        },
        {
            "Model": "U-Net from scratch",
            "Score": 0.4859,
            "FG Dice": 0.2681,
            "FP Score": 0.9989,
            "Empty Acc": 0.9850,
            "Image Acc": 0.8911,
            "Macro F1": 0.3079,
            "Params (M)": 7.85,
        },
        {
            "Model": "ResNet-34 U-Net (pretrained)",
            "Score": 0.6544,
            "FG Dice": 0.5096,
            "FP Score": 0.9993,
            "Empty Acc": 0.9786,
            "Image Acc": 0.9371,
            "Macro F1": 0.7123,
            "Params (M)": 24.48,
        },
        {
            "Model": "MiT-B2 U-Net (2x upsampled)",
            "Score": 0.7451,
            "FG Dice": 0.6392,
            "FP Score": 0.9997,
            "Empty Acc": 0.9775,
            "Image Acc": 0.9563,
            "Macro F1": 0.7845,
            "Params (M)": 27.5,
        },
        {
            "Model": "MiT-B4 U-Net (own choice)",
            "Score": 0.7572,
            "FG Dice": 0.6560,
            "FP Score": 0.9997,
            "Empty Acc": 0.9801,
            "Image Acc": 0.9597,
            "Macro F1": 0.8082,
            "Params (M)": 64.1,
        },
        {
            "Model": "Ensemble + TTA + Tuned (Final)",
            "Score": 0.7919,
            "FG Dice": 0.7171,
            "FP Score": 0.9991,
            "Empty Acc": 0.9015,
            "Image Acc": 0.9103,
            "Macro F1": 0.7164,
            "Params (M)": 91.6,
        },
    ],
    "loss_ablation": [
        {"Loss": "Dice Alone (3 ep)", "Score": 0.5259, "Checkpoint Attached": "No"},
        {"Loss": "BCE Alone (3 ep)", "Score": 0.5533, "Checkpoint Attached": "Yes (ablation_bce)"},
        {"Loss": "BCE + Positive-Pair Dice (3 ep)", "Score": 0.6340, "Checkpoint Attached": "No"},
    ],
    "dataset_stats": [
        {"Class": "defect_a", "Images": 1081, "Share (%)": 9.49, "Median Area (px)": 247, "Val Images": 216},
        {"Class": "defect_b", "Images": 313, "Share (%)": 2.75, "Median Area (px)": 553, "Val Images": 63},
        {"Class": "defect_c", "Images": 4100, "Share (%)": 35.99, "Median Area (px)": 1103, "Val Images": 820},
        {"Class": "defect_d", "Images": 1707, "Share (%)": 14.98, "Median Area (px)": 2867, "Val Images": 342},
        {"Class": "Clean (No defect)", "Images": 5516, "Share (%)": 48.42, "Median Area (px)": 0, "Val Images": 1103},
    ],
    "per_class_mitb4": [
        {
            "Class": "defect_a",
            "Positive Pairs": 216,
            "Missed (%)": 30.56,
            "Dice < 0.5 (%)": 12.04,
            "Dice >= 0.5 (%)": 57.41,
            "Median Pred/True": 0.86,
            "False Alarms (%)": 2.33,
        },
        {
            "Class": "defect_b",
            "Positive Pairs": 63,
            "Missed (%)": 33.33,
            "Dice < 0.5 (%)": 12.70,
            "Dice >= 0.5 (%)": 53.97,
            "Median Pred/True": 0.95,
            "False Alarms (%)": 0.86,
        },
        {
            "Class": "defect_c",
            "Positive Pairs": 820,
            "Missed (%)": 12.56,
            "Dice < 0.5 (%)": 7.07,
            "Dice >= 0.5 (%)": 80.37,
            "Median Pred/True": 0.99,
            "False Alarms (%)": 4.52,
        },
        {
            "Class": "defect_d",
            "Positive Pairs": 342,
            "Missed (%)": 7.02,
            "Dice < 0.5 (%)": 1.75,
            "Dice >= 0.5 (%)": 91.23,
            "Median Pred/True": 1.02,
            "False Alarms (%)": 0.98,
        },
    ],
    "tuned_postprocessing": [
        {"Class": "defect_a", "Pixel Threshold": 0.40, "Min Area (px)": 80, "Presence Gate": 0.10, "Score Contrib": 0.1365},
        {"Class": "defect_b", "Pixel Threshold": 0.50, "Min Area (px)": 150, "Presence Gate": 0.05, "Score Contrib": 0.1011},
        {"Class": "defect_c", "Pixel Threshold": 0.35, "Min Area (px)": 100, "Presence Gate": 0.00, "Score Contrib": 0.3438},
        {"Class": "defect_d", "Pixel Threshold": 0.30, "Min Area (px)": 300, "Presence Gate": 0.00, "Score Contrib": 0.2106},
    ],
    "experiment_log": [
        {"No": 1, "Experiment": "Baseline TinyUNet", "Val Score": "0.5243 (thr 0.3) / 0.4576 (thr 0.5)", "Takeaway": "Lower cutoff helped; thr 0.9 collapsed to 0.3001 floor while naive Dice looked 0.84."},
        {"No": 2, "Experiment": "U-Net from scratch, milestone 2", "Val Score": "0.4407", "Takeaway": "Stayed at 0.3000 floor for 2 epochs before learning defects."},
        {"No": 3, "Experiment": "Loss ablation, ResNet-34 U-Net", "Val Score": "0.5533 / 0.5259 / 0.6340", "Takeaway": "BCE + Dice beat BCE alone by +0.0807 in 3 epochs with identical seed."},
        {"No": 4, "Experiment": "Milestone 4 recipe on ResNet-34", "Val Score": "0.6544", "Takeaway": "Positive-pair Dice, weighted sampling, EMA, cosine decay (5 epochs)."},
        {"No": 5, "Experiment": "Same recipe, scratch U-Net", "Val Score": "0.4859", "Takeaway": "0.17 behind ResNet-34 under similar short budget."},
        {"No": 6, "Experiment": "MiT-B4 U-Net", "Val Score": "0.7572", "Takeaway": "Largest single gain; SegFormer encoder reached best epoch 17."},
        {"No": 7, "Experiment": "MiT-B2, 2x vertical upsampling", "Val Score": "0.7451", "Takeaway": "Close to MiT-B4 with 27.5M params vs 64.1M."},
        {"No": 8, "Experiment": "Flip test-time augmentation", "Val Score": "0.7608", "Takeaway": "+0.0036 gain on MiT-B4 across 4 flip views."},
        {"No": 9, "Experiment": "Ensemble MiT-B4 + MiT-B2 (default)", "Val Score": "0.7607", "Takeaway": "Equal to MiT-B4 alone before per-class tuning."},
        {"No": 10, "Experiment": "Tuned post-processing (final)", "Val Score": "0.7919 (LB 0.72205)", "Takeaway": "+0.0312 boost via per-class thresholds, area filters, and gates."},
    ],
    "failure_analysis": [
        {
            "Failure": "Collapse to empty output",
            "Root Cause": "84.2% empty pairs reward predicting background everywhere under plain BCE.",
            "Mitigation": "Positive-pair Dice loss, inverse-sqrt weighted sampling, pretrained encoders.",
        },
        {
            "Failure": "Submission rejected for null values",
            "Root Cause": "Blank CSV cells read as NaN/null by Kaggle parser.",
            "Mitigation": "Encode empty masks with single-space token and run strict round-trip validator.",
        },
        {
            "Failure": "Mild overfitting of MiT-B4",
            "Root Cause": "64.1M parameter model on 9,114 training strips drifted after epoch 17.",
            "Mitigation": "EMA decay 0.999, mild spatial/intensity augmentations, early stopping (patience 12).",
        },
        {
            "Failure": "Rare defects missed (Defect A & B)",
            "Root Cause": "30.6% of Defect A and 33.3% of Defect B positives missed at 0.50 cutoff.",
            "Mitigation": "Weighted sampler (2.74% -> 7.99% for B) and lower per-class thresholds/gates.",
        },
        {
            "Failure": "Validation-to-Leaderboard gap (~0.07)",
            "Root Cause": "Thresholds tuned on same validation split; test distribution shift on Defect C.",
            "Mitigation": "Recommended out-of-fold cross-validation tuning and separate presence classifier.",
        },
    ],
}


@dataclass
class ComponentStat:
    defect_class: str
    component_id: int
    area_px: int
    coverage_pct: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    centroid: tuple[float, float]     # (cx, cy)
    max_prob: float
    mean_prob: float
    laplacian_ratio: float


def decode_image(image_bytes: bytes) -> tuple[Image.Image, bool, tuple[int, int]]:
    """Decode uploaded image bytes into canonical 800x128 grayscale Image."""
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("L")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Unsupported image format. Upload a valid PNG, JPEG, BMP, or TIFF image."
        ) from exc

    original_size = image.size
    resized = original_size != (IMAGE_WIDTH, IMAGE_HEIGHT)
    if resized:
        image = image.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
    return image, resized, original_size


def compute_entropy_map(probabilities: np.ndarray) -> np.ndarray:
    """Compute normalized pixel-wise Bernoulli uncertainty entropy across 4 classes in [0, 1]."""
    p = np.clip(probabilities.astype(np.float32), 1e-6, 1.0 - 1e-6)
    entropy = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))  # [0, 1] per class
    return entropy.max(axis=0)


def blend_cam_overlay(gray: Image.Image, cam_map: np.ndarray, alpha: float = 0.58) -> Image.Image:
    """Blend a [0, 1] Grad-CAM or uncertainty saliency map onto the grayscale strip."""
    base = np.asarray(gray.convert("RGB"), dtype=np.float32)
    heat = np.asarray(make_heatmap(cam_map, colormap="Thermal"), dtype=np.float32)
    weight = np.clip(cam_map[..., None] * alpha, 0.0, alpha)
    blended = (1.0 - weight) * base + weight * heat
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def compute_threshold_sweep(
    probabilities: np.ndarray,
    presence: np.ndarray,
    gates: tuple[float, float, float, float],
) -> list[dict[str, Any]]:
    """Sweep pixel cutoff from 0.05 to 0.95 to show pixel-area sensitivity per class."""
    rows: list[dict[str, Any]] = []
    for thr in np.round(np.arange(0.05, 0.96, 0.05), 2):
        for i, label in enumerate(CLASS_LABELS):
            if float(presence[i]) <= float(gates[i]):
                px = 0
            else:
                px = int((probabilities[i] > thr).sum())
            rows.append({"Threshold": float(thr), "Class": label, "Pixels": px})
    return rows


def compute_strip_profile(
    probabilities: np.ndarray,
    masks: np.ndarray,
    bin_width: int = 10,
) -> list[dict[str, Any]]:
    """Compute 1D longitudinal defect density & peak probability across the 800px strip."""
    rows: list[dict[str, Any]] = []
    for x0 in range(0, IMAGE_WIDTH, bin_width):
        x1 = min(IMAGE_WIDTH, x0 + bin_width)
        center_x = (x0 + x1) / 2.0
        for i, label in enumerate(CLASS_LABELS):
            mask_slice = masks[i, :, x0:x1]
            prob_slice = probabilities[i, :, x0:x1]
            rows.append(
                {
                    "X (px)": center_x,
                    "Class": label,
                    "Coverage (%)": round(float(mask_slice.mean() * 100.0), 2),
                    "Peak Prob": round(float(prob_slice.max()), 3),
                }
            )
    return rows


def is_empty_rle(rle: str | None) -> bool:
    return not (isinstance(rle, str) and rle.strip() != "")


def rle_encode(mask: np.ndarray) -> str:
    """Encode a 2D binary mask as 1-based, column-major RLE string."""
    pixels = np.concatenate([[0], np.asarray(mask, dtype=np.uint8).flatten(order="F"), [0]])
    runs = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs.tolist()))


def rle_decode(rle: str | None, shape: tuple[int, int] = (IMAGE_HEIGHT, IMAGE_WIDTH)) -> np.ndarray:
    """Decode a 1-based, column-major RLE string into a binary mask."""
    h, w = shape
    flat = np.zeros(h * w, dtype=np.uint8)
    if is_empty_rle(rle):
        return flat.reshape((h, w), order="F")
    tokens = np.asarray(str(rle).strip().split(), dtype=np.int64)
    if len(tokens) % 2 != 0:
        raise ValueError("RLE string must contain an even number of integers (start length pairs).")
    starts = np.maximum(tokens[0::2] - 1, 0)
    ends = np.minimum(starts + tokens[1::2], h * w)
    for start, end in zip(starts, ends):
        if end > start:
            flat[start:end] = 1
    return flat.reshape((h, w), order="F")


def rle_roundtrip_ok(mask: np.ndarray) -> tuple[str, bool]:
    encoded = rle_encode(mask)
    decoded = rle_decode(encoded, mask.shape)
    return encoded, bool(np.array_equal(decoded, mask.astype(np.uint8)))


def remove_small_components(mask: np.ndarray, minimum_area: int) -> np.ndarray:
    if minimum_area <= 1 or not mask.any():
        return mask.astype(bool)
    labels, component_count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    areas = np.bincount(labels.ravel(), minlength=component_count + 1)
    keep = areas >= minimum_area
    keep[0] = False
    return keep[labels]


def postprocess_predictions(
    probabilities: np.ndarray,
    presence: np.ndarray,
    thresholds: tuple[float, float, float, float],
    gates: tuple[float, float, float, float],
    min_areas: tuple[int, int, int, int],
) -> np.ndarray:
    """Apply per-class threshold, presence gate, and 8-connected minimum component area filter."""
    masks = []
    for i in range(len(CLASS_NAMES)):
        if float(presence[i]) <= float(gates[i]):
            masks.append(np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH), dtype=bool))
            continue
        raw_mask = probabilities[i] > float(thresholds[i])
        cleaned = remove_small_components(raw_mask, int(min_areas[i]))
        masks.append(cleaned)
    return np.stack(masks, axis=0)


def extract_component_stats(
    gray: Image.Image,
    probabilities: np.ndarray,
    masks: np.ndarray,
) -> list[ComponentStat]:
    """Extract 8-connected component bounding boxes, confidence stats, and Laplacian texture ratio."""
    gray_arr = np.asarray(gray, dtype=np.float32) / 255.0
    laplacian = ndimage.laplace(gray_arr)
    any_defect = masks.any(axis=0)
    bg_mask = ~any_defect
    bg_lap_var = float(np.var(laplacian[bg_mask])) if bg_mask.any() else 1e-6
    bg_lap_var = max(bg_lap_var, 1e-8)

    stats: list[ComponentStat] = []
    structure = np.ones((3, 3), dtype=np.uint8)
    for class_idx, class_name in enumerate(CLASS_NAMES):
        mask = masks[class_idx]
        if not mask.any():
            continue
        labeled, count = ndimage.label(mask, structure=structure)
        slices = ndimage.find_objects(labeled)
        prob_map = probabilities[class_idx]
        for comp_id in range(1, count + 1):
            slc = slices[comp_id - 1]
            if slc is None:
                continue
            y_slice, x_slice = slc
            sub_label = labeled[slc] == comp_id
            area = int(sub_label.sum())
            ys, xs = np.nonzero(sub_label)
            cy = float(y_slice.start + ys.mean())
            cx = float(x_slice.start + xs.mean())
            sub_prob = prob_map[slc][sub_label]
            sub_lap = laplacian[slc][sub_label]
            lap_var = float(np.var(sub_lap)) if area > 1 else 0.0
            stats.append(
                ComponentStat(
                    defect_class=class_name,
                    component_id=comp_id,
                    area_px=area,
                    coverage_pct=(area / TOTAL_PIXELS) * 100.0,
                    bbox=(int(x_slice.start), int(y_slice.start), int(x_slice.stop - 1), int(y_slice.stop - 1)),
                    centroid=(cx, cy),
                    max_prob=float(sub_prob.max()),
                    mean_prob=float(sub_prob.mean()),
                    laplacian_ratio=lap_var / bg_lap_var,
                )
            )
    stats.sort(key=lambda item: item.area_px, reverse=True)
    return stats


def make_overlay(
    gray: Image.Image,
    masks: np.ndarray,
    mode: str = "Fill + Contours",
    opacity: float = 0.55,
    show_boxes: bool = False,
    components: list[ComponentStat] | None = None,
) -> Image.Image:
    """Render defect masks onto the grayscale strip with configurable fill, contours, and bounding boxes."""
    base = np.asarray(gray.convert("RGB"), dtype=np.float32)
    alpha = float(np.clip(opacity, 0.05, 0.95))
    draw_fill = mode in {"Tinted Fill", "Fill + Contours"}
    draw_contours = mode in {"Contour Only", "Fill + Contours"}

    for idx, mask in enumerate(masks):
        if not mask.any():
            continue
        color = CLASS_COLORS_RGB[idx]
        if draw_fill:
            base[mask] = (1.0 - alpha) * base[mask] + alpha * color
        if draw_contours:
            eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
            border = mask & (~eroded)
            base[border] = color

    result = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

    if show_boxes and components:
        draw = ImageDraw.Draw(result)
        color_map = dict(zip(CLASS_NAMES, CLASS_COLORS_HEX))
        for comp in components:
            x1, y1, x2, y2 = comp.bbox
            color_hex = color_map[comp.defect_class]
            pad_x1 = max(0, x1 - 2)
            pad_y1 = max(0, y1 - 2)
            pad_x2 = min(IMAGE_WIDTH - 1, x2 + 2)
            pad_y2 = min(IMAGE_HEIGHT - 1, y2 + 2)
            draw.rectangle([pad_x1, pad_y1, pad_x2, pad_y2], outline=color_hex, width=1)
            label = f"{comp.defect_class[-1].upper()}#{comp.component_id} {comp.area_px}px"
            text_y = max(1, pad_y1 - 11) if pad_y1 >= 12 else min(IMAGE_HEIGHT - 12, pad_y2 + 2)
            draw.text((pad_x1, text_y), label, fill=color_hex)

    return result


def make_heatmap(
    prob_map: np.ndarray,
    colormap: str = "Thermal",
    cutoff: float | None = None,
) -> Image.Image:
    """Colorize a 2D probability map [0, 1] using custom vector gradients."""
    p = np.clip(prob_map, 0.0, 1.0)
    if colormap == "Grayscale":
        rgb = np.stack([p, p, p], axis=-1) * 255.0
    elif colormap == "Emerald-Cyan":
        r = np.clip((p - 0.55) / 0.45, 0.0, 1.0) * 230.0
        g = np.clip(p * 1.15, 0.0, 1.0) * 235.0
        b = np.clip(0.18 + 0.82 * np.sqrt(p), 0.0, 1.0) * 225.0
        rgb = np.stack([r, g, b], axis=-1)
    elif colormap == "Viridis":
        r = np.clip(1.6 * p - 0.55, 0.0, 1.0) * 250.0 + 30.0 * (1.0 - p)
        g = np.clip(1.25 * (p ** 0.75), 0.0, 1.0) * 230.0
        b = np.clip(0.55 + 0.5 * np.sin(np.pi * p) - 0.45 * p, 0.0, 1.0) * 220.0
        rgb = np.stack([r, g, b], axis=-1)
    else:  # Thermal (dark navy -> magenta -> amber -> white-hot)
        r = np.clip(2.2 * p - 0.15, 0.0, 1.0) * 255.0
        g = np.clip(2.1 * p - 0.85, 0.0, 1.0) * 245.0
        b = np.clip(0.35 * np.sin(np.pi * np.clip(p * 1.3, 0, 1)) + np.clip(2.2 * p - 1.4, 0, 1), 0.0, 1.0) * 255.0
        rgb = np.stack([r, g, b], axis=-1)

    if cutoff is not None:
        above = p > cutoff
        eroded = ndimage.binary_erosion(above, structure=np.ones((3, 3), dtype=bool))
        contour = above & (~eroded)
        rgb[contour] = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def crop_component_zoom(
    gray: Image.Image,
    overlay: Image.Image,
    prob_map: np.ndarray,
    bbox: tuple[int, int, int, int],
    pad: int = 24,
) -> tuple[Image.Image, Image.Image, Image.Image]:
    """Crop padded grayscale, overlay, and heatmap around a detected component bounding box."""
    x1, y1, x2, y2 = bbox
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(IMAGE_WIDTH, x2 + pad + 1)
    cy2 = min(IMAGE_HEIGHT, y2 + pad + 1)
    box = (cx1, cy1, cx2, cy2)
    heat = make_heatmap(prob_map, colormap="Thermal")
    return gray.crop(box), overlay.crop(box), heat.crop(box)


def compute_official_metric(
    pred_masks: np.ndarray,
    gt_masks: np.ndarray,
) -> dict[str, Any]:
    """Compute exact official SurfaceGuard competition metric on a 4-class mask pair."""
    fg_dices: list[float] = []
    fp_scores: list[float] = []
    ea_scores: list[float] = []
    per_class: list[dict[str, Any]] = []

    for i, name in enumerate(CLASS_NAMES):
        p = pred_masks[i].astype(bool)
        g = gt_masks[i].astype(bool)
        p_sum = int(p.sum())
        g_sum = int(g.sum())
        inter = int((p & g).sum())

        if g_sum > 0:
            dice = (2.0 * inter) / (p_sum + g_sum)
            fg_dices.append(dice)
            pair_type = "Positive (Defect Present)"
            pair_score = dice
        else:
            fp_term = 1.0 - (p_sum / float(TOTAL_PIXELS))
            ea_term = 1.0 if p_sum == 0 else 0.0
            fp_scores.append(fp_term)
            ea_scores.append(ea_term)
            pair_type = "Empty (Clean)"
            pair_score = 0.20 * fp_term + 0.10 * ea_term

        per_class.append(
            {
                "Class": name,
                "Pair Type": pair_type,
                "GT Pixels": g_sum,
                "Pred Pixels": p_sum,
                "Intersection": inter,
                "Pair Metric": round(float(pair_score), 4),
            }
        )

    fg = float(np.mean(fg_dices)) if fg_dices else 0.0
    fp = float(np.mean(fp_scores)) if fp_scores else 1.0
    ea = float(np.mean(ea_scores)) if ea_scores else 1.0
    score = 0.70 * fg + 0.20 * fp + 0.10 * ea
    return {
        "score": score,
        "fg": fg,
        "fp": fp,
        "ea": ea,
        "pos_count": len(fg_dices),
        "empty_count": len(fp_scores),
        "per_class": per_class,
    }


def pil_to_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_rle_csv(
    records: list[dict[str, Any]],
    kaggle_null_safe: bool = True,
) -> str:
    """Build Kaggle-style RLE CSV for one or more inspected images."""
    empty_token = " " if kaggle_null_safe else ""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["image_id", "defect_type", "mask_rle", "width", "height"])
    for rec in records:
        image_id = rec["image_id"]
        masks = rec["masks"]
        for i, name in enumerate(CLASS_NAMES):
            rle = rle_encode(masks[i])
            writer.writerow([image_id, name, rle if rle else empty_token, IMAGE_WIDTH, IMAGE_HEIGHT])
    return buf.getvalue()


def build_html_report(
    image_id: str,
    gray: Image.Image,
    overlay: Image.Image,
    masks: np.ndarray,
    presence: np.ndarray,
    thresholds: tuple[float, float, float, float],
    gates: tuple[float, float, float, float],
    min_areas: tuple[int, int, int, int],
    use_tta: bool,
    latency_ms: float,
    components: list[ComponentStat],
    feedback_entries: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a self-contained HTML inspection certificate with embedded visuals."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    gray_b64 = pil_to_base64(gray)
    overlay_b64 = pil_to_base64(overlay)
    total_px = int(masks.sum())
    detected = [CLASS_NAMES[i] for i in range(4) if masks[i].any()]
    status_text = f"ANOMALY DETECTED ({', '.join(detected)})" if detected else "CLEAN SURFACE (NO DEFECTS PASSED)"

    class_rows = []
    for i, name in enumerate(CLASS_NAMES):
        px = int(masks[i].sum())
        rle, rt_ok = rle_roundtrip_ok(masks[i])
        rle_preview = (rle[:64] + "...") if len(rle) > 64 else (rle or "(empty)")
        class_rows.append(
            f"<tr><td><span class='dot' style='background:{CLASS_COLORS_HEX[i]}'></span>{name}</td>"
            f"<td>{presence[i]:.2%}</td><td>{thresholds[i]:.2f}</td><td>{gates[i]:.2f}</td>"
            f"<td>{min_areas[i]} px</td><td>{px:,} px ({px/TOTAL_PIXELS:.2%})</td>"
            f"<td><code>{html.escape(rle_preview)}</code> ({'OK' if rt_ok else 'FAIL'})</td></tr>"
        )

    comp_rows = []
    for comp in components[:30]:
        comp_rows.append(
            f"<tr><td>{comp.defect_class}</td><td>#{comp.component_id}</td>"
            f"<td>{comp.area_px:,} px</td><td>{comp.bbox}</td>"
            f"<td>{comp.max_prob:.3f}</td><td>{comp.mean_prob:.3f}</td>"
            f"<td>{comp.laplacian_ratio:.2f}x</td></tr>"
        )
    if not comp_rows:
        comp_rows.append("<tr><td colspan='7'>No connected defect components passed the active filters.</td></tr>")

    fb_html = ""
    if feedback_entries:
        fb_items = "".join(
            f"<li><strong>{html.escape(str(item.get('verdict', 'Note')))}</strong> "
            f"[{html.escape(str(item.get('target_class', 'All')))}] — "
            f"{html.escape(str(item.get('notes', '')))} "
            f"<span class='muted'>({html.escape(str(item.get('timestamp', '')))})</span></li>"
            for item in feedback_entries
        )
        fb_html = f"<section><h2>Operator QA Feedback</h2><ul>{fb_items}</ul></section>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>SurfaceGuard AI Inspection Report — {html.escape(image_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#090e1a; color:#e6edf8; margin:0; padding:32px; }}
  .wrap {{ max-width:1040px; margin:0 auto; background:#10182b; border:1px solid rgba(168,189,224,0.18); border-radius:18px; padding:28px 32px; }}
  h1, h2 {{ margin:0 0 10px 0; letter-spacing:-0.02em; }}
  h1 {{ font-size:26px; }}
  h2 {{ font-size:16px; color:#8de8cd; text-transform:uppercase; letter-spacing:0.08em; margin-top:24px; }}
  .meta {{ display:flex; flex-wrap:wrap; gap:14px; color:#9eb0c9; font-size:13px; margin-bottom:20px; }}
  .badge {{ display:inline-block; padding:5px 12px; border-radius:999px; font-weight:700; font-size:12px; background:rgba(65,214,174,0.14); color:#7ef0cf; border:1px solid rgba(65,214,174,0.35); }}
  .img-box {{ margin:14px 0; background:#070b14; border:1px solid rgba(168,189,224,0.16); border-radius:12px; padding:12px; }}
  .img-box img {{ width:100%; height:auto; border-radius:6px; display:block; }}
  .img-cap {{ font-size:12px; color:#9eb0c9; margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:10px; font-size:13px; }}
  th, td {{ text-align:left; padding:9px 10px; border-bottom:1px solid rgba(168,189,224,0.14); }}
  th {{ color:#9eb0c9; font-weight:600; }}
  .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:7px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size:12px; color:#9cd1ff; }}
  .muted {{ color:#8fa0b8; font-size:12px; }}
  @media print {{ body {{ background:#fff; color:#111; }} .wrap {{ background:#fff; border:1px solid #ddd; }} }}
</style>
</head>
<body>
<div class="wrap">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;">
    <div>
      <div class="muted">SURFACEGUARD AI · INSPECTION CERTIFICATE</div>
      <h1>Surface Strip Inspection Report</h1>
    </div>
    <span class="badge">{html.escape(status_text)}</span>
  </div>
  <div class="meta">
    <span><strong>Image ID:</strong> {html.escape(image_id)}</span>
    <span><strong>Timestamp:</strong> {timestamp}</span>
    <span><strong>Checkpoint:</strong> ResNet-34 U-Net (ablation_bce)</span>
    <span><strong>TTA:</strong> {'4-View Flip TTA' if use_tta else 'Single Pass'}</span>
    <span><strong>Latency:</strong> {latency_ms:.1f} ms</span>
    <span><strong>Marked Pixels:</strong> {total_px:,} / {TOTAL_PIXELS:,}</span>
  </div>

  <h2>Visual Inspection</h2>
  <div class="img-box">
    <img src="data:image/png;base64,{gray_b64}" alt="Grayscale input"/>
    <div class="img-cap">Normalized 800 x 128 grayscale model input</div>
  </div>
  <div class="img-box">
    <img src="data:image/png;base64,{overlay_b64}" alt="Defect overlay"/>
    <div class="img-cap">Predicted segmentation overlay with active thresholds and component filters</div>
  </div>

  <h2>Class Telemetry & RLE Encoding</h2>
  <table>
    <thead><tr><th>Class</th><th>Presence Score</th><th>Pixel Thr</th><th>Gate</th><th>Min Area</th><th>Marked Area</th><th>Column-Major RLE (Verified)</th></tr></thead>
    <tbody>{''.join(class_rows)}</tbody>
  </table>

  <h2>Detected Connected Components (8-Neighborhood)</h2>
  <table>
    <thead><tr><th>Class</th><th>ID</th><th>Area</th><th>BBox (x1,y1,x2,y2)</th><th>Max Prob</th><th>Mean Prob</th><th>Laplacian Texture Ratio</th></tr></thead>
    <tbody>{''.join(comp_rows)}</tbody>
  </table>

  {fb_html}

  <p class="muted" style="margin-top:24px;">
    Model Scope: ResNet-34 U-Net 3-epoch BCE ablation checkpoint (report validation score 0.5533).
    For research and diagnostic demonstration only.
  </p>
</div>
</body>
</html>"""


def build_zip_bundle(
    image_id: str,
    gray: Image.Image,
    overlay_tinted: Image.Image,
    overlay_annotated: Image.Image,
    probabilities: np.ndarray,
    masks: np.ndarray,
    presence: np.ndarray,
    thresholds: tuple[float, float, float, float],
    gates: tuple[float, float, float, float],
    min_areas: tuple[int, int, int, int],
    use_tta: bool,
    latency_ms: float,
    resized: bool,
    components: list[ComponentStat],
    html_report: str,
) -> bytes:
    """Package masks, overlays, probability heatmaps, RLE CSV, JSON metadata, and HTML report into a ZIP."""
    rle_map = {}
    roundtrip_map = {}
    for i, name in enumerate(CLASS_NAMES):
        encoded, ok = rle_roundtrip_ok(masks[i])
        rle_map[name] = encoded
        roundtrip_map[name] = ok

    details = {
        "image_id": image_id,
        "model": "ResNet-34 U-Net (ablation_bce checkpoint)",
        "input_size": [IMAGE_HEIGHT, IMAGE_WIDTH],
        "input_was_resized": resized,
        "flip_tta_4view": use_tta,
        "inference_latency_ms": round(latency_ms, 2),
        "pixel_thresholds": dict(zip(CLASS_NAMES, thresholds)),
        "presence_gates": dict(zip(CLASS_NAMES, gates)),
        "minimum_component_areas": dict(zip(CLASS_NAMES, min_areas)),
        "predicted_pixel_counts": {name: int(masks[i].sum()) for i, name in enumerate(CLASS_NAMES)},
        "image_presence_probabilities": {
            name: round(float(presence[i]), 6) for i, name in enumerate(CLASS_NAMES)
        },
        "rle_roundtrip_verified": roundtrip_map,
        "components": [
            {
                "defect_class": c.defect_class,
                "component_id": c.component_id,
                "area_px": c.area_px,
                "coverage_pct": round(c.coverage_pct, 4),
                "bbox": list(c.bbox),
                "centroid": [round(c.centroid[0], 1), round(c.centroid[1], 1)],
                "max_prob": round(c.max_prob, 4),
                "mean_prob": round(c.mean_prob, 4),
                "laplacian_ratio": round(c.laplacian_ratio, 3),
            }
            for c in components
        ],
    }

    rle_csv = build_rle_csv([{"image_id": image_id, "masks": masks}], kaggle_null_safe=True)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for i, name in enumerate(CLASS_NAMES):
            mask_img = Image.fromarray((masks[i] * 255).astype(np.uint8))
            mask_buf = io.BytesIO()
            mask_img.save(mask_buf, format="PNG")
            archive.writestr(f"masks/{name}.png", mask_buf.getvalue())

            heat_img = make_heatmap(probabilities[i], colormap="Thermal", cutoff=thresholds[i])
            heat_buf = io.BytesIO()
            heat_img.save(heat_buf, format="PNG")
            archive.writestr(f"heatmaps/{name}_prob.png", heat_buf.getvalue())

        for filename, img in (
            ("input_grayscale.png", gray),
            ("overlay_tinted.png", overlay_tinted),
            ("overlay_annotated.png", overlay_annotated),
        ):
            img_buf = io.BytesIO()
            img.save(img_buf, format="PNG")
            archive.writestr(filename, img_buf.getvalue())

        archive.writestr("rle_submission.csv", rle_csv)
        archive.writestr("inspection_report.html", html_report)
        archive.writestr("prediction.json", json.dumps(details, indent=2))
    return buffer.getvalue()

