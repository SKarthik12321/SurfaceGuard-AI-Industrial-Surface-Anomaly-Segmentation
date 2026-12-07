# SurfaceGuard AI — Industrial Surface Anomaly Segmentation

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=SKarthik12321%2FSurfaceGuard-AI-Industrial-Surface-Anomaly-Segmentation&branch=main&mainModule=app.py)

SurfaceGuard AI is a Streamlit application for interactive inspection of industrial
surface images. It runs a four-class segmentation model and provides visual diagnostics,
post-processing controls, and exportable inspection results.

> **Model scope:** The included checkpoint is a ResNet-34 U-Net trained with BCE loss
> (the `ablation_bce` experiment). The project report records a validation score of
> **0.5533** for this checkpoint. The report's higher **0.7919** ensemble result was
> produced by separate MiT-B4 and MiT-B2 models, test-time augmentation, and tuned
> post-processing; those ensemble weights are not included here. Treat this application
> as a research/demo tool, not a production inspection system or a substitute for
> qualified human review.

## Application preview

### Live inspection

![SurfaceGuard AI live inspection workspace](docs/screenshots/01_live_inspection.png)

### Segmentation diagnostics and exports

![SurfaceGuard AI segmentation diagnostics](docs/screenshots/02_active_diagnostics.png)

## Features

- **Live inspection:** Upload a grayscale or color surface image and inspect predicted
  masks for Defect A–D.
- **Configurable post-processing:** Adjust per-class pixel cutoffs, image-level presence
  gates, and minimum connected-component areas; start from a sensitivity, conservative
  QA, or baseline preset.
- **Visual diagnostics:** Explore segmentation overlays, an interactive original-vs-mask
  curtain, an optical loupe, probability heatmaps, Grad-CAM explanations, uncertainty,
  threshold sensitivity, and component-level details.
- **Batch queue:** Run multiple images and export combined predictions.
- **Operator QA log:** Record inspection feedback and download its log.
- **Exports:** Download masks, overlays, an HTML inspection certificate, RLE CSV,
  telemetry JSON, and a ZIP bundle.
- **Metric lab and report:** Review project metrics, model comparisons, and ablation
  results.

The four independent output channels are `defect_a`, `defect_b`, `defect_c`, and
`defect_d`. This demo uses an 800 × 128 model input: images at that size are kept as-is;
other image sizes are resized. Supported uploads are PNG, JPEG, BMP, and TIFF.

## Run locally

Python 3.11 is recommended. From the project directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically <http://localhost:8501>). Upload an
inspection image, tune the controls as needed, and select **Analyze surface**.

The app's interface starts without loading PyTorch or the model checkpoint. The model is
loaded and cached when the first image is analyzed; that first inference reconstructs a
temporary PyTorch checkpoint from the included `ablation_bce/` directory. Inference uses
CUDA when available, Apple MPS when available, and otherwise CPU.

## Deploy on Streamlit Community Cloud

The repository is structured for Streamlit Community Cloud:

1. Push this repository to GitHub. Include the complete `ablation_bce/` directory and
   `requirements.txt`; the checkpoint is required for inference.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) and choose **Create app**.
3. Select this GitHub repository, the `main` branch, and `app.py` as the app file.
4. Choose **Deploy** and wait for the initial dependency installation and model load.

The cloud app URL is assigned by Streamlit after deployment. This step requires access
to a Streamlit Community Cloud account and cannot be completed just by pushing code to
GitHub.

### Deployment notes

- The checkpoint is approximately 94 MB across multiple files. Keep every file under
  GitHub's 100 MB per-file limit and commit the full checkpoint directory.
- PyTorch and torchvision are the largest dependencies, so initial cloud builds can take
  several minutes. The model itself loads on the first inference rather than blocking the
  initial app screen.
- Uploaded images are sent to and processed by the hosting server. Do not submit
  confidential inspection images unless the hosting environment is approved for them.
- Set secrets only in the hosting provider's secret manager. Do not commit credentials
  or `.streamlit/secrets.toml`.

## Repository layout

```text
.
├── app.py                         # Streamlit user interface and workflows
├── model.py                       # ResNet-34 U-Net, checkpoint loading, inference
├── surfaceguard_utils.py          # Image processing, metrics, and export helpers
├── ui_assets.py                   # Shared visual components and styling
├── requirements.txt               # Python dependencies
├── .streamlit/config.toml         # Streamlit theme and server configuration
├── ablation_bce/                  # Required model checkpoint files
└── docs/screenshots/              # README application screenshots
```

The standalone project-report PDF and research notebook are not part of this public
deployment repository; they contain personal identifiers and are not required to run the
application. The report's benchmark tables are available in the app.

## Model and responsible use

The model predicts four defect masks independently and exposes threshold and filtering
controls so an operator can review alternative operating points. The report includes
additional experiments and metrics; reported performance should not be assumed to
generalize to a different camera, material, lighting setup, or production line.

Validate the model on representative, locally collected data and establish an approved
human-review process before considering operational use. The application does not
provide a guarantee of defect detection or quality certification.
