# XAI Analysis Utilities

Tools for generating explainability overlays on YOLO-based perception models. The main entry point is a Grad-CAM style video pipeline that bundles several attribution methods from [Captum](https://captum.ai/).

## Requirements

- Python 3.9+
- [`torch`](https://pytorch.org/get-started/locally/) with CUDA if GPU acceleration is desired
- [`ultralytics`](https://pypi.org/project/ultralytics/)
- [`captum`](https://captum.ai/) (official docs explain each attribution algorithm)
- `opencv-python`, `numpy`, `tqdm`

Install the dependencies into your environment:

```bash
pip install torch ultralytics captum opencv-python numpy tqdm
```

## Usage

The CLI lives at `scripts/gradcam_video.py`. It loads a YOLO detector, runs the selected attribution method on each frame, and writes a blended heatmap video.

```bash
python scripts/gradcam_video.py \
  --video-path /path/to/input.mp4 \
  --model-path /path/to/yolo_weights.pt \
  --cam-method gradcam \
  --output-path outputs/sample.mp4 \
  --draw-boxes
```

Common flags:

- `--cam-method`: choose among `gradcam`, `guided_gradcam`, `integrated_gradients`, `occlusion`, `gradient_shap`, `deeplift_shap`, `lime`, `attention`
- `--target-class`: limit attributions to a class name or index (default aggregates all classes)
- `--target-layer`: layer index or name for Grad-CAM/attention visualisations
- `--batch-size`: number of frames processed together (helps GPU utilisation)
- `--draw-boxes`: overlay detector outputs
- `--no-display`: disable the OpenCV preview window

YOLO weight files and input videos can live anywhere; point the CLI to them via `--model-path` and `--video-path`. The output path accepts either a file name (e.g. `output.mp4`) or a stem (e.g. `outputs/run1`)—the script appends the attribution method automatically.

## Attribution Methods

Captum implementations power the saliency generation. Refer to the [Captum documentation](https://captum.ai/api/) for deeper technical details.

- **gradcam**: LayerGradCam traces gradients through feature maps to highlight spatial regions most responsible for predictions.
- **guided_gradcam**: Blends Grad-CAM with Guided Backpropagation to sharpen the resulting heatmap.
- **integrated_gradients**: Accumulates gradients along a straight-line path from a neutral baseline to the input for stable attributions.
- **occlusion**: Slides a window of baseline pixels across the image to measure how masking affects the prediction.
- **gradient_shap**: Samples between a baseline distribution and the input while adding noise to estimate SHAP values via gradients.
- **deeplift_shap**: A DeepLIFT-based SHAP approximation using multiple baseline samples to capture non-linear effects.
- **lime**: Perturbs superpixel segments and fits a local linear surrogate model to explain the prediction for each region.
- **attention**: Extracts attention maps from transformer-style layers inside the YOLO backbone and resizes them to the frame.

Each attribution method accepts additional tuning knobs (window sizes, sample counts, etc.) exposed through CLI flags; run `python scripts/gradcam_video.py --help` for the full list.

## Repository Structure

- `scripts/gradcam_video.py`: main video processing pipeline and CLI
- `output_*.mp4`: example outputs produced with different attribution methods

---
