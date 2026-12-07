from __future__ import annotations

import base64
import hashlib
import io
import json
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from surfaceguard_utils import (
    CLASS_COLORS_HEX,
    CLASS_LABELS,
    CLASS_METADATA,
    CLASS_NAMES,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PIXEL_MEAN,
    PIXEL_STD,
    REPORT_TABLES,
    THRESHOLD_PRESETS,
    TOTAL_PIXELS,
    blend_cam_overlay,
    build_html_report,
    build_rle_csv,
    build_zip_bundle,
    compute_entropy_map,
    compute_official_metric,
    compute_strip_profile,
    compute_threshold_sweep,
    crop_component_zoom,
    decode_image,
    extract_component_stats,
    make_heatmap,
    make_overlay,
    pil_to_base64,
    postprocess_predictions,
    rle_decode,
    rle_roundtrip_ok,
)
from ui_assets import (
    inject_global_styles,
    render_class_metric_card,
    render_hero,
    render_html,
    render_interactive_curtain,
    render_section_header,
)


if TYPE_CHECKING:
    import torch


APP_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = APP_DIR / "ablation_bce"
REPORT_PDF_PATH = APP_DIR / "SurfaceGuard AI Project Report.pdf"

WORKSPACES = [
    "Live Inspection",
    "Batch Queue",
    "Formulas & Metric Lab",
    "Project Report",
    "Operator QA Log",
]

st.set_page_config(
    page_title="SurfaceGuard AI Studio",
    page_icon="SG",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_styles()


def choose_device() -> torch.device:
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@st.cache_resource(show_spinner="Loading ResNet-34 U-Net checkpoint (ablation_bce)…")
def get_model() -> tuple[torch.nn.Module, torch.device]:
    import torch

    from model import load_surfaceguard_model

    device = choose_device()
    model = load_surfaceguard_model(CHECKPOINT_DIR, device)
    return model, device


def _image_to_tensor(gray: Image.Image, device: torch.device) -> torch.Tensor:
    import torch

    pixel_values = np.asarray(gray, dtype=np.float32) / 255.0
    normalized = (pixel_values - PIXEL_MEAN) / PIXEL_STD
    return torch.from_numpy(normalized[None, None]).to(device)


@st.cache_data(show_spinner=False, max_entries=24)
def run_raw_inference(
    image_bytes: bytes,
    use_tta: bool,
) -> tuple[bytes, np.ndarray, np.ndarray, np.ndarray, bool, tuple[int, int], float]:
    """Decode, normalize, and run raw forward pass (cached separately from post-processing)."""
    gray, resized, original_size = decode_image(image_bytes)
    from model import predict_with_tta

    model, device = get_model()
    tensor = _image_to_tensor(gray, device)

    t0 = time.perf_counter()
    seg_prob, cls_prob, tta_std = predict_with_tta(model, tensor, use_tta=use_tta)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return (
        gray.tobytes(),
        seg_prob.numpy(),
        cls_prob.numpy(),
        tta_std.numpy(),
        resized,
        original_size,
        latency_ms,
    )


@st.cache_data(show_spinner=False, max_entries=24)
def run_gradcam_map(image_bytes: bytes, class_idx: int, target_head: str) -> np.ndarray:
    gray, _, _ = decode_image(image_bytes)
    from model import compute_gradcam

    model, device = get_model()
    tensor = _image_to_tensor(gray, device)
    cam = compute_gradcam(model, tensor, class_idx=class_idx, target_head=target_head)
    return cam.numpy()


def init_session_state() -> None:
    if "feedback_log" not in st.session_state:
        st.session_state["feedback_log"] = []
    defaults = THRESHOLD_PRESETS["Standard Baseline (0.50 / Gate 0.50)"]
    for i, name in enumerate(CLASS_NAMES):
        st.session_state.setdefault(f"thr_{name}", defaults["thresholds"][i])
        st.session_state.setdefault(f"gate_{name}", defaults["gates"][i])
        st.session_state.setdefault(f"area_{name}", defaults["min_areas"][i])
    st.session_state.setdefault("batch_results", [])


def apply_preset_callback() -> None:
    selected = st.session_state["preset_selector"]
    if selected in THRESHOLD_PRESETS:
        cfg = THRESHOLD_PRESETS[selected]
        for i, name in enumerate(CLASS_NAMES):
            st.session_state[f"thr_{name}"] = float(cfg["thresholds"][i])
            st.session_state[f"gate_{name}"] = float(cfg["gates"][i])
            st.session_state[f"area_{name}"] = int(cfg["min_areas"][i])


def add_feedback_entry(
    image_id: str,
    verdict: str,
    target_class: str,
    severity: str,
    notes: str,
    use_tta: bool,
    thresholds: tuple[float, ...],
) -> None:
    st.session_state["feedback_log"].append(
        {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "image_id": image_id,
            "verdict": verdict,
            "target_class": target_class,
            "severity": severity,
            "notes": notes.strip() or "No additional comment",
            "tta_enabled": use_tta,
            "thresholds": str(tuple(round(t, 2) for t in thresholds)),
        }
    )


def render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.markdown("### Inspection Engine")
        use_tta = st.toggle(
            "4-View Flip TTA",
            value=False,
            help="Averages predictions across original, H-flip, V-flip, and HV-flip views and measures orientation uncertainty.",
        )
        overlay_mode = st.selectbox(
            "Overlay rendering",
            ["Fill + Contours", "Tinted Fill", "Contour Only"],
            index=0,
        )
        opacity = st.slider("Overlay tint opacity", 0.15, 0.90, 0.55, 0.05)
        show_boxes = st.toggle("Show bounding boxes & IDs", value=True)
        heatmap_cmap = st.selectbox(
            "Probability heatmap palette",
            ["Thermal", "Emerald-Cyan", "Viridis", "Grayscale"],
            index=0,
        )

        st.markdown("---")
        st.markdown("### Threshold & Filter Tuning")
        preset_options = list(THRESHOLD_PRESETS.keys()) + ["Custom"]
        preset = st.selectbox(
            "Operating preset",
            preset_options,
            key="preset_selector",
            on_change=apply_preset_callback,
        )
        if preset in THRESHOLD_PRESETS:
            st.caption(THRESHOLD_PRESETS[preset]["description"])

        with st.expander("Pixel cutoffs by class", expanded=True):
            thresholds = tuple(
                st.slider(
                    f"{CLASS_LABELS[i]} cutoff",
                    0.05,
                    0.95,
                    key=f"thr_{name}",
                    step=0.01,
                )
                for i, name in enumerate(CLASS_NAMES)
            )
        with st.expander("Presence gates (image-level)", expanded=False):
            gates = tuple(
                st.slider(
                    f"{CLASS_LABELS[i]} gate",
                    0.00,
                    0.95,
                    key=f"gate_{name}",
                    step=0.01,
                )
                for i, name in enumerate(CLASS_NAMES)
            )
        with st.expander("Min component area (8-connected px)", expanded=False):
            min_areas = tuple(
                st.slider(
                    f"{CLASS_LABELS[i]} min area",
                    0,
                    1000,
                    key=f"area_{name}",
                    step=10,
                )
                for i, name in enumerate(CLASS_NAMES)
            )

        st.markdown("---")
        st.caption(
            "Checkpoint: `ablation_bce` (ResNet-34 U-Net, 24.48M params, 3-epoch BCE ablation; val 0.5533). "
            "Report final score (0.7919 val / 0.72205 LB) used MiT-B4 + MiT-B2 ensemble."
        )

    return {
        "use_tta": use_tta,
        "overlay_mode": overlay_mode,
        "opacity": opacity,
        "show_boxes": show_boxes,
        "heatmap_cmap": heatmap_cmap,
        "thresholds": thresholds,
        "gates": gates,
        "min_areas": min_areas,
    }


def render_live_inspection(cfg: dict[str, Any]) -> None:
    render_section_header("scan", "01 / Steel Strip Image Upload")

    uploaded = st.file_uploader(
        "Drop a grayscale or color surface inspection image (PNG, JPEG, BMP, TIFF — native 800 x 128 recommended)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )

    if uploaded is None:
        st.info("Upload a steel-strip image above to run segmentation, optical loupe inspection, Grad-CAM explainability, and RLE export.")
        spec_cols = st.columns(4)
        for i, name in enumerate(CLASS_NAMES):
            meta = CLASS_METADATA[name]
            with spec_cols[i]:
                render_html(
                    f'<div class="sg-card">'
                    f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">'
                    f'<span class="sg-dot" style="background:{CLASS_COLORS_HEX[i]};"></span>'
                    f'<strong style="color:#eef3fc;">{meta["title"]}</strong></div>'
                    f'<div style="font-size:0.83rem;color:#c5d3ea;margin-bottom:6px;">{meta["morphology"]}</div>'
                    f'<div style="font-size:0.75rem;color:#8296b4;">Train share: {meta["train_share"]}<br>Median size: {meta["median_area"]}</div>'
                    f'</div>'
                )
        return

    image_bytes = uploaded.getvalue()
    image_id = uploaded.name
    try:
        preview_gray, was_resized, orig_size = decode_image(image_bytes)
    except ValueError as exc:
        st.error(str(exc))
        return

    meta_c1, meta_c2, meta_c3 = st.columns([1.8, 1.0, 1.0])
    meta_c1.metric("Uploaded File", image_id)
    meta_c2.metric("Original Resolution", f"{orig_size[0]} × {orig_size[1]} px")
    meta_c3.metric("Model Input Geometry", f"{IMAGE_WIDTH} × {IMAGE_HEIGHT} px" + (" (Resized)" if was_resized else " (Native)"))

    img_hash = hashlib.sha256(image_bytes).hexdigest()
    ctrl_c1, ctrl_c2 = st.columns([1.0, 2.2])
    with ctrl_c1:
        auto_run = st.toggle("Reactive auto-inference", value=True)
    with ctrl_c2:
        run_clicked = st.button("Run Surface Segmentation", type="primary", width="stretch")

    if auto_run or run_clicked:
        with st.spinner("Running ResNet-34 U-Net inference…"):
            try:
                gray_bytes, probs, presence, tta_std, resized, orig_size, latency_ms = run_raw_inference(
                    image_bytes, cfg["use_tta"]
                )
            except (FileNotFoundError, RuntimeError, OSError, ValueError) as exc:
                st.error(f"Model inference failed: {exc}")
                return
        st.session_state["latest_raw"] = {
            "hash": img_hash,
            "use_tta": cfg["use_tta"],
            "gray_bytes": gray_bytes,
            "probs": probs,
            "presence": presence,
            "tta_std": tta_std,
            "resized": resized,
            "latency_ms": latency_ms,
        }

    raw = st.session_state.get("latest_raw")
    if raw is None or raw["hash"] != img_hash or raw["use_tta"] != cfg["use_tta"]:
        st.caption("Click **Run Surface Segmentation** to process the uploaded image.")
        return

    gray = Image.frombytes("L", (IMAGE_WIDTH, IMAGE_HEIGHT), raw["gray_bytes"])
    probabilities: np.ndarray = raw["probs"]
    presence: np.ndarray = raw["presence"]
    tta_std: np.ndarray = raw["tta_std"]
    latency_ms: float = raw["latency_ms"]

    masks = postprocess_predictions(
        probabilities,
        presence,
        cfg["thresholds"],
        cfg["gates"],
        cfg["min_areas"],
    )
    components = extract_component_stats(gray, probabilities, masks)
    overlay_tinted = make_overlay(
        gray,
        masks,
        mode=cfg["overlay_mode"],
        opacity=cfg["opacity"],
        show_boxes=False,
        components=components,
    )
    overlay_display = make_overlay(
        gray,
        masks,
        mode=cfg["overlay_mode"],
        opacity=cfg["opacity"],
        show_boxes=cfg["show_boxes"],
        components=components,
    )
    overlay_annotated = make_overlay(
        gray,
        masks,
        mode="Fill + Contours",
        opacity=cfg["opacity"],
        show_boxes=True,
        components=components,
    )

    st.markdown("---")
    render_section_header("layers", "02 / Inspection Telemetry & Optical Diagnostics")

    active_classes = [CLASS_LABELS[i] for i in range(4) if masks[i].any()]
    total_marked_px = int(masks.sum())
    s1, s2, s3, s4 = st.columns([2.2, 1.0, 1.0, 1.0])
    with s1:
        if active_classes:
            st.success(
                f"Detected {', '.join(active_classes)} · {total_marked_px:,} px ({total_marked_px/TOTAL_PIXELS:.2%}) · "
                f"{len(components)} component(s)"
            )
        else:
            st.info("Clean prediction: no pixels passed the active cutoffs, presence gates, and area filters.")
    s2.metric("Pass Mode", "4-View TTA" if cfg["use_tta"] else "Single Pass")
    s3.metric("Latency", f"{latency_ms:.1f} ms")
    s4.metric("Components", f"{len(components)}")

    card_cols = st.columns(4)
    for i, col in enumerate(card_cols):
        with col:
            render_class_metric_card(
                name=CLASS_LABELS[i],
                color_hex=CLASS_COLORS_HEX[i],
                presence_prob=float(presence[i]),
                pixel_count=int(masks[i].sum()),
                threshold=cfg["thresholds"][i],
                gate=cfg["gates"][i],
                passed=bool(masks[i].any()),
            )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    (
        tab_loupe,
        tab_xai,
        tab_heatmaps,
        tab_sweep,
        tab_zoom,
        tab_masks,
        tab_gt,
        tab_feedback,
    ) = st.tabs(
        [
            "Optical Loupe & Profile",
            "Grad-CAM & Uncertainty",
            "Probability Heatmaps",
            "Threshold Sensitivity",
            "Component Zoom & Texture",
            "Binary Masks & RLE",
            "Ground-Truth Scorer",
            "Operator QA",
        ]
    )

    with tab_loupe:
        st.caption(
            "Interactive split-curtain comparison with live 4x circular optical magnifier lens. "
            "Drag horizontally to wipe between Original Grayscale and Predicted Defect Overlay."
        )
        render_interactive_curtain(pil_to_base64(gray), pil_to_base64(overlay_display))

        legend_html = " &nbsp;&nbsp; ".join(
            f"<span style='color:{c};font-weight:600;'>● {lbl}</span>"
            for lbl, c in zip(CLASS_LABELS, CLASS_COLORS_HEX)
        )
        render_html(f'<div style="margin:6px 0 12px 0;">{legend_html}</div>')

        profile_df = pd.DataFrame(compute_strip_profile(probabilities, masks, bin_width=10))
        profile_chart = (
            alt.Chart(profile_df)
            .mark_area(opacity=0.45, line=True)
            .encode(
                x=alt.X("X (px):Q", scale=alt.Scale(domain=[0, IMAGE_WIDTH]), title="Longitudinal Coil Axis (0 – 800 px)"),
                y=alt.Y("Coverage (%):Q", title="Defect Coverage (%)"),
                color=alt.Color("Class:N", scale=alt.Scale(domain=CLASS_LABELS, range=CLASS_COLORS_HEX)),
                tooltip=["X (px)", "Class", "Coverage (%)", "Peak Prob"],
            )
            .properties(height=190, title="1D Longitudinal Defect Density Profile Along Strip")
        )
        st.altair_chart(profile_chart, width="stretch")

    with tab_xai:
        render_section_header("xai", "Neural Attribution (Dual-Scale Grad-CAM) & Predictive Uncertainty")
        x1, x2 = st.columns([1.2, 1.2])
        cam_class_idx = x1.selectbox(
            "Explain defect class",
            range(4),
            format_func=lambda idx: CLASS_LABELS[idx],
        )
        cam_head = x2.segmented_control(
            "Attribution target head",
            ["Segmentation Logits", "Image Presence Head"],
            default="Segmentation Logits",
        )
        target_key = "presence" if cam_head == "Image Presence Head" else "segmentation"

        with st.spinner("Computing ResNet-34 layer3+layer4 Grad-CAM gradients…"):
            cam_map = run_gradcam_map(image_bytes, cam_class_idx, target_key)
        cam_overlay = blend_cam_overlay(gray, cam_map, alpha=0.62)
        st.image(
            cam_overlay,
            caption=f"ResNet-34 Dual-Scale Grad-CAM for {CLASS_LABELS[cam_class_idx]} ({cam_head})",
            width="stretch",
        )

        entropy_map = compute_entropy_map(probabilities)
        entropy_overlay = blend_cam_overlay(gray, entropy_map, alpha=0.65)
        st.image(
            entropy_overlay,
            caption="Predictive Uncertainty (Max Pixel Bernoulli Entropy H(p)) — highlights borderline boundary pixels",
            width="stretch",
        )

        if cfg["use_tta"]:
            tta_disagreement = np.clip(tta_std.max(axis=0) * 3.0, 0.0, 1.0)
            tta_overlay = blend_cam_overlay(gray, tta_disagreement, alpha=0.68)
            st.image(
                tta_overlay,
                caption="4-View Flip TTA Disagreement Map (scaled 3x std across Orig / H / V / HV views)",
                width="stretch",
            )
        else:
            st.info("Enable **4-View Flip TTA** in the sidebar to compute the orientation-consistency disagreement map.")

    with tab_heatmaps:
        show_cutoff_contour = st.toggle("Overlay active threshold contour in white", value=True)
        h_cols = st.columns(2, gap="large")
        for i in range(4):
            with h_cols[i % 2]:
                cutoff = cfg["thresholds"][i] if show_cutoff_contour else None
                h_img = make_heatmap(probabilities[i], colormap=cfg["heatmap_cmap"], cutoff=cutoff)
                st.markdown(
                    f"**{CLASS_LABELS[i]}** · Max prob `{probabilities[i].max():.3f}` · "
                    f"Mean prob `{probabilities[i].mean():.4f}` · Presence `{presence[i]:.1%}`"
                )
                st.image(h_img, width="stretch")

    with tab_sweep:
        st.caption(
            "Real-time threshold sensitivity analysis computed directly on this image's probability maps. "
            "Use the inflection point of each curve to pick balanced pixel cutoffs in the sidebar."
        )
        sweep_df = pd.DataFrame(compute_threshold_sweep(probabilities, presence, cfg["gates"]))
        sweep_chart = (
            alt.Chart(sweep_df)
            .mark_line(point=True, strokeWidth=2.5)
            .encode(
                x=alt.X("Threshold:Q", scale=alt.Scale(domain=[0.05, 0.95]), title="Pixel Probability Cutoff"),
                y=alt.Y("Pixels:Q", title="Predicted Defect Pixels"),
                color=alt.Color("Class:N", scale=alt.Scale(domain=CLASS_LABELS, range=CLASS_COLORS_HEX)),
                tooltip=["Threshold", "Class", "Pixels"],
            )
            .properties(height=270, title="Predicted Pixel Area vs. Cutoff Sensitivity")
        )
        mean_thr = float(np.mean(cfg["thresholds"]))
        thr_rule = alt.Chart(pd.DataFrame({"Threshold": [mean_thr]})).mark_rule(
            color="#e2e8f0", strokeDash=[5, 4], strokeWidth=1.5
        ).encode(x="Threshold:Q")
        st.altair_chart(sweep_chart + thr_rule, width="stretch")

        st.dataframe(
            sweep_df.pivot(index="Threshold", columns="Class", values="Pixels").reset_index(),
            width="stretch",
            hide_index=True,
        )

    with tab_zoom:
        if not components:
            st.info("No connected components passed the active filters. Lower thresholds or minimum area in the sidebar.")
        else:
            comp_labels = [
                f"{c.defect_class} #{c.component_id} — {c.area_px:,} px | max p={c.max_prob:.3f} | lap={c.laplacian_ratio:.2f}x"
                for c in components
            ]
            selected_idx = st.selectbox("Inspect connected component", range(len(components)), format_func=lambda idx: comp_labels[idx])
            comp = components[selected_idx]
            class_idx = CLASS_NAMES.index(comp.defect_class)
            pad_px = st.slider("Context padding around bounding box (px)", 8, 64, 24, 4)
            z_gray, z_over, z_heat = crop_component_zoom(
                gray, overlay_annotated, probabilities[class_idx], comp.bbox, pad=pad_px
            )
            zc1, zc2, zc3 = st.columns(3)
            zc1.image(z_gray, caption="Grayscale Crop", width="stretch")
            zc2.image(z_over, caption="Annotated Overlay Crop", width="stretch")
            zc3.image(z_heat, caption="Probability Heatmap Crop", width="stretch")

            t1, t2, t3, t4, t5 = st.columns(5)
            t1.metric("Area", f"{comp.area_px:,} px")
            t2.metric("Strip Share", f"{comp.coverage_pct:.3f}%")
            t3.metric("Max / Mean Prob", f"{comp.max_prob:.2f} / {comp.mean_prob:.2f}")
            t4.metric("Laplacian Ratio", f"{comp.laplacian_ratio:.2f}x")
            t5.metric("BBox (x1,y1,x2,y2)", f"{comp.bbox}")

            comp_df = pd.DataFrame(
                [
                    {
                        "Class": c.defect_class,
                        "ID": c.component_id,
                        "Area (px)": c.area_px,
                        "Strip (%)": round(c.coverage_pct, 3),
                        "BBox": str(c.bbox),
                        "Centroid": f"({c.centroid[0]:.1f}, {c.centroid[1]:.1f})",
                        "Max Prob": round(c.max_prob, 3),
                        "Mean Prob": round(c.mean_prob, 3),
                        "Laplacian Ratio": round(c.laplacian_ratio, 2),
                    }
                    for c in components
                ]
            )
            st.dataframe(comp_df, width="stretch", hide_index=True)

    with tab_masks:
        st.caption("1-based column-major Run-Length Encoding verified via decode round-trip.")
        m_cols = st.columns(2, gap="large")
        for i in range(4):
            with m_cols[i % 2]:
                mask_img = Image.fromarray((masks[i] * 255).astype(np.uint8))
                rle_str, rt_ok = rle_roundtrip_ok(masks[i])
                st.markdown(f"**{CLASS_LABELS[i]}** · {int(masks[i].sum()):,} px · Round-trip: `{'VERIFIED' if rt_ok else 'FAILED'}`")
                st.image(mask_img, width="stretch")
                st.code(rle_str if rle_str else "<empty mask>", language="text")

    with tab_gt:
        st.caption(
            "Paste Ground-Truth 1-based column-major RLE strings for any class to compute the exact "
            "official metric: Score = 0.70 * FG + 0.20 * FP + 0.10 * EA."
        )
        gt_inputs: dict[str, str] = {}
        gt_cols = st.columns(2)
        for i, name in enumerate(CLASS_NAMES):
            with gt_cols[i % 2]:
                gt_inputs[name] = st.text_input(
                    f"Ground-truth RLE for {CLASS_LABELS[i]} (leave blank for clean)",
                    value="",
                    key=f"gt_rle_{name}",
                )
        if st.button("Compute Official Score vs Ground Truth", type="primary"):
            try:
                gt_masks = np.stack([rle_decode(gt_inputs[name]) for name in CLASS_NAMES], axis=0)
                metrics = compute_official_metric(masks, gt_masks)
                sc1, sc2, sc3, sc4 = st.columns(4)
                sc1.metric("Official Score", f"{metrics['score']:.4f}")
                sc2.metric("FG Dice (0.70)", f"{metrics['fg']:.4f}")
                sc3.metric("FP Score (0.20)", f"{metrics['fp']:.4f}")
                sc4.metric("Empty Acc (0.10)", f"{metrics['ea']:.4f}")
                st.dataframe(pd.DataFrame(metrics["per_class"]), width="stretch", hide_index=True)
            except ValueError as exc:
                st.error(f"Invalid RLE input: {exc}")

    with tab_feedback:
        st.caption("Log operator QA observations on this strip. Saved entries appear in the HTML certificate and QA Log.")
        with st.form("inline_feedback_form", clear_on_submit=True):
            fb1, fb2, fb3 = st.columns(3)
            verdict = fb1.selectbox("Assessment", ["Accurate", "False Positive", "Missed Defect", "Boundary Drift"])
            target_cls = fb2.selectbox("Defect Class", ["All Classes"] + CLASS_LABELS)
            severity = fb3.selectbox("Priority", ["Low", "Medium", "Critical"])
            notes = st.text_area("Inspector notes", placeholder="e.g., Faint Defect A pit detected accurately after lowering threshold.")
            if st.form_submit_button("Save QA Feedback", type="primary"):
                add_feedback_entry(
                    image_id=image_id,
                    verdict=verdict,
                    target_class=target_cls,
                    severity=severity,
                    notes=notes,
                    use_tta=cfg["use_tta"],
                    thresholds=cfg["thresholds"],
                )
                st.success("Feedback recorded in session QA log.")

    st.markdown("---")
    render_section_header("download", "03 / Export Bundles, Reports & RLE")

    related_fb = [f for f in st.session_state["feedback_log"] if f["image_id"] == image_id]
    html_report = build_html_report(
        image_id=image_id,
        gray=gray,
        overlay=overlay_annotated,
        masks=masks,
        presence=presence,
        thresholds=cfg["thresholds"],
        gates=cfg["gates"],
        min_areas=cfg["min_areas"],
        use_tta=cfg["use_tta"],
        latency_ms=latency_ms,
        components=components,
        feedback_entries=related_fb,
    )
    rle_csv = build_rle_csv([{"image_id": image_id, "masks": masks}], kaggle_null_safe=True)
    zip_bundle = build_zip_bundle(
        image_id=image_id,
        gray=gray,
        overlay_tinted=overlay_tinted,
        overlay_annotated=overlay_annotated,
        probabilities=probabilities,
        masks=masks,
        presence=presence,
        thresholds=cfg["thresholds"],
        gates=cfg["gates"],
        min_areas=cfg["min_areas"],
        use_tta=cfg["use_tta"],
        latency_ms=latency_ms,
        resized=raw["resized"],
        components=components,
        html_report=html_report,
    )
    json_payload = json.dumps(
        {
            "image_id": image_id,
            "checkpoint": "ablation_bce",
            "tta": cfg["use_tta"],
            "latency_ms": round(latency_ms, 2),
            "presence": {CLASS_NAMES[i]: round(float(presence[i]), 6) for i in range(4)},
            "pixel_counts": {CLASS_NAMES[i]: int(masks[i].sum()) for i in range(4)},
            "components": len(components),
        },
        indent=2,
    )

    dl1, dl2, dl3, dl4 = st.columns(4)
    dl1.download_button(
        "Download Full Bundle (.zip)",
        data=zip_bundle,
        file_name=f"surfaceguard_{Path(image_id).stem}.zip",
        mime="application/zip",
        type="primary",
        width="stretch",
    )
    dl2.download_button(
        "Inspection Certificate (.html)",
        data=html_report,
        file_name=f"surfaceguard_report_{Path(image_id).stem}.html",
        mime="text/html",
        width="stretch",
    )
    dl3.download_button(
        "RLE Submission (.csv)",
        data=rle_csv,
        file_name=f"surfaceguard_rle_{Path(image_id).stem}.csv",
        mime="text/csv",
        width="stretch",
    )
    dl4.download_button(
        "Telemetry (.json)",
        data=json_payload,
        file_name=f"surfaceguard_telemetry_{Path(image_id).stem}.json",
        mime="application/json",
        width="stretch",
    )


def render_batch_queue(cfg: dict[str, Any]) -> None:
    render_section_header("batch", "Batch Steel Strip Inspection Queue")
    st.caption("Upload multiple steel-strip images to run segmentation across the entire batch and export combined RLE CSV and overlays.")

    batch_files = st.file_uploader(
        "Drop multiple strip images (PNG, JPEG, BMP, TIFF)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if batch_files and st.button("Process Batch Queue", type="primary", width="stretch"):
        progress = st.progress(0.0, text="Starting batch inference…")
        results = []
        for idx, f in enumerate(batch_files):
            try:
                gray_bytes, probs, presence, _, resized, orig_size, latency_ms = run_raw_inference(
                    f.getvalue(), cfg["use_tta"]
                )
            except ValueError as exc:
                st.warning(f"Skipped {f.name}: {exc}")
                continue
            gray = Image.frombytes("L", (IMAGE_WIDTH, IMAGE_HEIGHT), gray_bytes)
            masks = postprocess_predictions(
                probs, presence, cfg["thresholds"], cfg["gates"], cfg["min_areas"]
            )
            comps = extract_component_stats(gray, probs, masks)
            overlay = make_overlay(
                gray,
                masks,
                mode=cfg["overlay_mode"],
                opacity=cfg["opacity"],
                show_boxes=cfg["show_boxes"],
                components=comps,
            )
            results.append(
                {
                    "image_id": f.name,
                    "gray": gray,
                    "overlay": overlay,
                    "masks": masks,
                    "presence": presence,
                    "components": comps,
                    "latency_ms": latency_ms,
                    "resized": resized,
                }
            )
            progress.progress((idx + 1) / len(batch_files), text=f"Processed {idx + 1}/{len(batch_files)}: {f.name}")
        st.session_state["batch_results"] = results
        progress.empty()

    batch_results = st.session_state.get("batch_results", [])
    if not batch_results:
        st.info("Upload two or more images above and click **Process Batch Queue**.")
        return

    defective_count = sum(1 for r in batch_results if r["masks"].any())
    total_px = sum(int(r["masks"].sum()) for r in batch_results)
    mean_ms = float(np.mean([r["latency_ms"] for r in batch_results]))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Strips Processed", len(batch_results))
    k2.metric("Defective Strips", defective_count)
    k3.metric("Total Marked Pixels", f"{total_px:,}")
    k4.metric("Avg Latency / Strip", f"{mean_ms:.1f} ms")

    rows = []
    for r in batch_results:
        m = r["masks"]
        p = r["presence"]
        rows.append(
            {
                "Image ID": r["image_id"],
                "Detected Classes": ", ".join(CLASS_NAMES[i] for i in range(4) if m[i].any()) or "Clean",
                "Total Pixels": int(m.sum()),
                "Defect A px": int(m[0].sum()),
                "Defect B px": int(m[1].sum()),
                "Defect C px": int(m[2].sum()),
                "Defect D px": int(m[3].sum()),
                "Max Presence": round(float(p.max()), 3),
                "Components": len(r["components"]),
                "Latency (ms)": round(r["latency_ms"], 1),
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    chosen_id = st.selectbox("Inspect batch item overlay", [r["image_id"] for r in batch_results])
    chosen_rec = next(r for r in batch_results if r["image_id"] == chosen_id)
    render_interactive_curtain(pil_to_base64(chosen_rec["gray"]), pil_to_base64(chosen_rec["overlay"]))

    combined_csv = build_rle_csv(batch_results, kaggle_null_safe=True)
    batch_zip_buf = io.BytesIO()
    with zipfile.ZipFile(batch_zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("batch_rle_submission.csv", combined_csv)
        zf.writestr("batch_summary.json", json.dumps(rows, indent=2))
        for r in batch_results:
            stem = Path(r["image_id"]).stem
            ov_buf = io.BytesIO()
            r["overlay"].save(ov_buf, format="PNG")
            zf.writestr(f"overlays/{stem}_overlay.png", ov_buf.getvalue())

    b1, b2 = st.columns(2)
    b1.download_button(
        "Download Batch RLE CSV (.csv)",
        data=combined_csv,
        file_name="surfaceguard_batch_rle.csv",
        mime="text/csv",
        type="primary",
        width="stretch",
    )
    b2.download_button(
        "Download Batch Overlays & Summary (.zip)",
        data=batch_zip_buf.getvalue(),
        file_name="surfaceguard_batch_bundle.zip",
        mime="application/zip",
        width="stretch",
    )


def render_formulas_lab() -> None:
    render_section_header("formula", "Mathematical Formulations & Metric Simulator")

    f_col1, f_col2 = st.columns(2, gap="large")
    with f_col1:
        render_html(
            '<div class="sg-formula-box"><div class="sg-formula-title">1. Official Competition Metric</div>'
            '<div class="sg-formula-desc">Evaluated over all (image, defect class) pairs split into positive truth S_pos and empty truth S_empty (A = 102,400 px).</div></div>'
        )
        st.latex(r"\text{Score} = 0.70 \cdot \text{FG} + 0.20 \cdot \text{FP} + 0.10 \cdot \text{EA}")
        st.latex(
            r"\text{FG} = \frac{1}{|S_{\text{pos}}|} \sum_{k \in S_{\text{pos}}} \frac{2 |P_k \cap G_k|}{|P_k| + |G_k|}"
        )
        st.latex(
            r"\text{FP} = \frac{1}{|S_{\text{empty}}|} \sum_{k \in S_{\text{empty}}} \left(1 - \frac{|P_k|}{A}\right), \quad "
            r"\text{EA} = \frac{1}{|S_{\text{empty}}|} \sum_{k \in S_{\text{empty}}} \mathbb{I}[|P_k| = 0]"
        )

        render_html(
            '<div class="sg-formula-box"><div class="sg-formula-title">2. All-Empty Baseline Floor</div>'
            '<div class="sg-formula-desc">Because 84.2% of image-class pairs are clean, predicting zero pixels everywhere scores 0.3000.</div></div>'
        )
        st.latex(r"P_k = \emptyset \;\forall k \implies \text{FG} = 0,\; \text{FP} = 1,\; \text{EA} = 1 \implies \text{Score} = 0.3000")

    with f_col2:
        render_html(
            '<div class="sg-formula-box"><div class="sg-formula-title">3. Training Loss & Predictive Entropy</div>'
            '<div class="sg-formula-desc">Positive-pair Dice avoids empty-mask gradient dilution; pixel Bernoulli entropy quantifies boundary uncertainty.</div></div>'
        )
        st.latex(
            r"\mathcal{L} = \mathcal{L}_{\text{BCE}}^{\text{pixel}} + \mathcal{L}_{\text{Dice}^+}^{\text{pos}} + 0.30 \cdot \mathcal{L}_{\text{BCE}}^{\text{presence}}"
        )
        st.latex(
            r"H(p) = -\Big(p \log_2 p + (1-p)\log_2(1-p)\Big)"
        )

        render_html(
            '<div class="sg-formula-box"><div class="sg-formula-title">4. Normalization & Gating Rule</div>'
            '<div class="sg-formula-desc">Canonical 128 x 800 normalization followed by threshold, presence gate, and 8-connected area filter.</div></div>'
        )
        st.latex(r"x_{\text{norm}} = \frac{x / 255 - 0.3470}{0.1884}")
        st.latex(
            r"\hat{M}_c(y, x) = \text{FilterArea}_{\ge A_{\min,c}}\!\Big(\mathbf{1}[p_c(y,x) > \tau_c] \cdot \mathbf{1}[q_c > g_c]\Big)"
        )

    st.markdown("---")
    render_section_header("report", "Interactive Official Metric Simulator")
    s1, s2, s3 = st.columns(3)
    sim_fg = s1.slider("Foreground Dice (FG)", 0.0, 1.0, 0.7171, 0.01)
    sim_fp_err_pct = s2.slider("Mean False-Positive Mask Area on Clean Pairs (%)", 0.0, 20.0, 0.09, 0.05)
    sim_ea = s3.slider("Empty Accuracy (EA)", 0.0, 1.0, 0.9015, 0.01)

    sim_fp = 1.0 - (sim_fp_err_pct / 100.0)
    sim_score = 0.70 * sim_fg + 0.20 * sim_fp + 0.10 * sim_ea
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Simulated Official Score", f"{sim_score:.4f}", f"{sim_score - 0.30:+.4f} vs floor")
    m2.metric("0.70 × FG Contribution", f"{0.70 * sim_fg:.4f}")
    m3.metric("0.20 × FP Contribution", f"{0.20 * sim_fp:.4f}")
    m4.metric("0.10 × EA Contribution", f"{0.10 * sim_ea:.4f}")

    st.markdown("---")
    render_section_header("scan", "Column-Major RLE Decoder Sandbox")
    sample_rle = st.text_input(
        "Paste any 1-based column-major RLE string",
        value="25620 42 25748 44 25876 46 26004 46 51230 35 51358 38 51486 40",
    )
    try:
        decoded = rle_decode(sample_rle)
        st.image(Image.fromarray(decoded * 255), caption=f"Decoded 128 x 800 Mask · {int(decoded.sum()):,} foreground pixels", width="stretch")
    except ValueError as exc:
        st.error(str(exc))


def render_project_report() -> None:
    render_section_header("report", "SurfaceGuard AI Project Report & Benchmarks")
    st.caption(
        "Verified metrics and ablation experiments from SurfaceGuard AI Project Report.pdf "
        "(11,393 train strips · 2,279 stratified validation strips · Kaggle LB 0.72205)."
    )

    if REPORT_PDF_PATH.is_file():
        pdf_bytes = REPORT_PDF_PATH.read_bytes()
        d1, d2 = st.columns([1.2, 2.5])
        with d1:
            st.download_button(
                "Download Full PDF Report (11 pages)",
                data=pdf_bytes,
                file_name=REPORT_PDF_PATH.name,
                mime="application/pdf",
                type="primary",
                width="stretch",
            )
        with d2:
            with st.expander("Preview PDF inline"):
                b64_pdf = base64.b64encode(pdf_bytes).decode("ascii")
                render_html(
                    f'<iframe src="data:application/pdf;base64,{b64_pdf}" width="100%" height="580" style="border:1px solid rgba(164,188,224,0.2);border-radius:12px;"></iframe>'
                )

    model_df = pd.DataFrame(REPORT_TABLES["model_comparison"])
    loss_df = pd.DataFrame(REPORT_TABLES["loss_ablation"])
    ds_df = pd.DataFrame(REPORT_TABLES["dataset_stats"])
    mit_df = pd.DataFrame(REPORT_TABLES["per_class_mitb4"])

    c1, c2 = st.columns([1.35, 1.0], gap="large")
    with c1:
        base_chart = alt.Chart(model_df).encode(
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 0.85]), title="Official Validation Score"),
            y=alt.Y("Model:N", sort=list(model_df["Model"]), title=None),
            tooltip=["Model", "Score", "FG Dice", "FP Score", "Empty Acc", "Macro F1", "Params (M)"],
        )
        bars = base_chart.mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6).encode(
            color=alt.condition(
                alt.datum.Model == "ResNet-34 U-Net (pretrained)",
                alt.value("#ffba49"),
                alt.value("#2dd4bf"),
            )
        )
        floor_rule = alt.Chart(pd.DataFrame({"x": [0.30]})).mark_rule(
            color="#ff5d73", strokeDash=[5, 4], strokeWidth=2
        ).encode(x="x:Q")
        st.altair_chart((bars + floor_rule).properties(height=270, title="Validation Score by Architecture (Red = 0.30 Floor)"), width="stretch")

    with c2:
        loss_chart = (
            alt.Chart(loss_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Loss:N", sort=list(loss_df["Loss"]), title=None),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 0.72]), title="3-Epoch Val Score"),
                color=alt.Color(
                    "Checkpoint Attached:N",
                    scale=alt.Scale(domain=["No", "Yes (ablation_bce)"], range=["#60a5fa", "#ffba49"]),
                ),
                tooltip=["Loss", "Score", "Checkpoint Attached"],
            )
            .properties(height=270, title="ResNet-34 Loss Ablation (3 Epochs, Seed 42)")
        )
        st.altair_chart(loss_chart, width="stretch")

    d_c1, d_c2 = st.columns(2, gap="large")
    with d_c1:
        defect_only = ds_df[ds_df["Class"] != "Clean (No defect)"]
        ds_chart = (
            alt.Chart(defect_only)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
            .encode(
                x=alt.X("Images:Q", title="Training Images with Defect (of 11,393)"),
                y=alt.Y("Class:N", sort=CLASS_NAMES, title=None),
                color=alt.Color("Class:N", scale=alt.Scale(domain=CLASS_NAMES, range=CLASS_COLORS_HEX), legend=None),
                tooltip=["Class", "Images", "Share (%)", "Median Area (px)", "Val Images"],
            )
            .properties(height=210, title="Dataset Class Imbalance (13:1 Ratio)")
        )
        st.altair_chart(ds_chart, width="stretch")
    with d_c2:
        mit_melt = mit_df.melt(
            id_vars=["Class"],
            value_vars=["Missed (%)", "Dice < 0.5 (%)", "Dice >= 0.5 (%)"],
            var_name="Outcome",
            value_name="Share (%)",
        )
        mit_chart = (
            alt.Chart(mit_melt)
            .mark_bar()
            .encode(
                x=alt.X("Share (%):Q", stack="normalize", title="Validation Positive Pair Breakdown"),
                y=alt.Y("Class:N", sort=CLASS_NAMES, title=None),
                color=alt.Color(
                    "Outcome:N",
                    scale=alt.Scale(
                        domain=["Dice >= 0.5 (%)", "Dice < 0.5 (%)", "Missed (%)"],
                        range=["#2dd4bf", "#ffba49", "#ff5d73"],
                    ),
                ),
                tooltip=["Class", "Outcome", "Share (%)"],
            )
            .properties(height=210, title="MiT-B4 Per-Class Validation Outcomes (thr 0.5, gate 0.5)")
        )
        st.altair_chart(mit_chart, width="stretch")

    t_tab1, t_tab2, t_tab3, t_tab4 = st.tabs(
        ["Model Comparison", "Experiment Log (1–10)", "Ensemble Tuned Thresholds", "Failure Analysis"]
    )
    with t_tab1:
        st.dataframe(model_df, width="stretch", hide_index=True)
    with t_tab2:
        st.dataframe(pd.DataFrame(REPORT_TABLES["experiment_log"]), width="stretch", hide_index=True)
    with t_tab3:
        st.dataframe(pd.DataFrame(REPORT_TABLES["tuned_postprocessing"]), width="stretch", hide_index=True)
    with t_tab4:
        st.dataframe(pd.DataFrame(REPORT_TABLES["failure_analysis"]), width="stretch", hide_index=True)


def render_feedback_log() -> None:
    render_section_header("feedback", "Operator Feedback & Quality Assurance Log")
    entries = st.session_state.get("feedback_log", [])

    if not entries:
        st.info("No operator feedback logged yet. Submit observations from **Live Inspection** or add a note below.")
    else:
        df = pd.DataFrame(entries)
        m1, m2, m3 = st.columns(3)
        m1.metric("Total QA Entries", len(df))
        accurate = int((df["verdict"] == "Accurate").sum())
        m2.metric("Verified Accurate", f"{accurate} ({accurate/len(df):.0%})")
        critical = int((df["severity"] == "Critical").sum())
        m3.metric("Critical Flags", critical)

        verdict_filter = st.multiselect(
            "Filter by verdict",
            sorted(df["verdict"].unique().tolist()),
            default=sorted(df["verdict"].unique().tolist()),
        )
        filtered = df[df["verdict"].isin(verdict_filter)]
        st.dataframe(filtered, width="stretch", hide_index=True)

        c1, c2, c3 = st.columns(3)
        c1.download_button(
            "Export QA Log (.csv)",
            data=filtered.to_csv(index=False),
            file_name="surfaceguard_qa_feedback.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
        c2.download_button(
            "Export QA Log (.json)",
            data=filtered.to_json(orient="records", indent=2),
            file_name="surfaceguard_qa_feedback.json",
            mime="application/json",
            width="stretch",
        )
        if c3.button("Clear Session QA Log", width="stretch"):
            st.session_state["feedback_log"] = []
            st.rerun()

    st.markdown("---")
    with st.form("standalone_qa_form", clear_on_submit=True):
        st.markdown("**Add General QA / Model Note**")
        q1, q2, q3 = st.columns(3)
        img_ref = q1.text_input("Image ID / Batch Ref", value="general_review")
        verdict = q2.selectbox("Assessment", ["Accurate", "False Positive", "Missed Defect", "Boundary Drift"])
        target_cls = q3.selectbox("Defect Class", ["All Classes"] + CLASS_LABELS)
        severity = st.selectbox("Priority", ["Low", "Medium", "Critical"])
        notes = st.text_area("Observation")
        if st.form_submit_button("Append QA Note", type="primary"):
            add_feedback_entry(img_ref, verdict, target_cls, severity, notes, False, (0.5, 0.5, 0.5, 0.5))
            st.success("Note added to QA log.")
            st.rerun()


def main() -> None:
    init_session_state()
    render_hero(
        device_label="Device selected on first run",
        model_status="Model loads on first analysis",
    )

    workspace = st.segmented_control(
        "Workspace",
        WORKSPACES,
        default="Live Inspection",
        label_visibility="collapsed",
        width="stretch",
    )
    if workspace is None:
        workspace = "Live Inspection"

    cfg = render_sidebar()

    if workspace == "Live Inspection":
        render_live_inspection(cfg)
    elif workspace == "Batch Queue":
        render_batch_queue(cfg)
    elif workspace == "Formulas & Metric Lab":
        render_formulas_lab()
    elif workspace == "Project Report":
        render_project_report()
    else:
        render_feedback_log()


if __name__ == "__main__":
    main()
