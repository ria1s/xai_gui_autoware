import cv2
import numpy as np
import torch
import torch.nn as nn
import time
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List, Sequence, Set

from ultralytics.nn.modules.head import Detect
from ultralytics import YOLO
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None
from captum.attr import (
    LayerGradCam,
    LayerAttribution,
    IntegratedGradients,
    GuidedBackprop,
    Occlusion,
    GradientShap,
    DeepLiftShap,
    Lime,
)
from captum._utils.common import _format_tensor_into_tuples
from ultralytics.nn.modules.block import Attention


def yolo_detect_sources(pytorch_model: nn.Module):
    # Find the Detect module and its inputs
    detect_idx, detect = next((i, m) for i, m in enumerate(pytorch_model.model) if isinstance(m, Detect))
    from_idxs = detect.f  # e.g., [17, 20, 23] (P3, P4, P5) — order is small→large
    return detect_idx, from_idxs

def _overlay_heatmap_on_image(rgb_image: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend normalized RGB image with heatmap produced by Grad-CAM."""
    heatmap_uint8 = np.uint8(np.clip(cam, 0, 1) * 255)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = (1 - alpha) * rgb_image + alpha * (heatmap_color.astype(np.float32) / 255.0)
    return np.uint8(np.clip(overlay, 0, 1) * 255)


@dataclass
class VideoProcessingConfig:
    video_path: str
    output_path: str | None = None
    display: bool = False
    batch_size: int = 1

    def resolve_output_path(self, cam_method: str) -> str | None:
        """Derive the final video path, appending the attribution method when needed."""
        if not self.output_path:
            return None

        path = Path(self.output_path)
        if path.suffix:
            new_name = f"{path.stem}-{cam_method}{path.suffix}"
            return str(path.with_name(new_name))

        return f"{self.output_path}-{cam_method}.mp4"


class _StackAwareDeepLiftShap(DeepLiftShap):
    """DeepLiftShap variant that supports modules invoked multiple times (e.g., MaxPool layers)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._stack_modules: Set[nn.Module] = set()

    def _forward_pre_hook(self, module, inputs):
        inputs_tuple = _format_tensor_into_tuples(inputs)
        stack = getattr(module, "_captum_dl_input_stack", [])
        stack.append(inputs_tuple[0].clone().detach())
        module._captum_dl_input_stack = stack
        module.input = stack[-1]
        self._stack_modules.add(module)

    def _forward_hook(self, module, inputs, outputs):
        outputs_tuple = _format_tensor_into_tuples(outputs)
        stack = getattr(module, "_captum_dl_output_stack", [])
        stack.append(outputs_tuple[0].clone().detach())
        module._captum_dl_output_stack = stack
        module.output = stack[-1]

    def _backward_hook(self, module, grad_input, grad_output):
        input_stack = getattr(module, "_captum_dl_input_stack", [])
        output_stack = getattr(module, "_captum_dl_output_stack", [])
        if not input_stack or not output_stack:
            raise RuntimeError(
                "DeepLiftShap missing stored activations; ensure module hooks executed correctly."
            )
        module.input = input_stack.pop()
        module.output = output_stack.pop()
        result = super()._backward_hook(module, grad_input, grad_output)
        if not input_stack:
            delattr(module, "_captum_dl_input_stack")
        if not output_stack:
            delattr(module, "_captum_dl_output_stack")
        return result

    def _remove_hooks(self, extra_hooks_to_remove):
        super()._remove_hooks(extra_hooks_to_remove)
        for module in list(self._stack_modules):
            if hasattr(module, "_captum_dl_input_stack"):
                delattr(module, "_captum_dl_input_stack")
            if hasattr(module, "_captum_dl_output_stack"):
                delattr(module, "_captum_dl_output_stack")
        self._stack_modules.clear()


class _YOLOCaptumWrapper(nn.Module):
    """Expose YOLO detection model with class-score aggregation for Captum."""

    def __init__(self, detection_model: nn.Module, target_class_idx: int | None):
        super().__init__()
        self.detection_model = detection_model
        self.target_class_idx = target_class_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._ensure_autograd_safe_state()
        inference_ctx = nullcontext()
        inference_mode_fn = getattr(torch, "inference_mode", None)
        is_inference_enabled = getattr(torch, "is_inference_mode_enabled", None)
        if inference_mode_fn and is_inference_enabled and is_inference_enabled():
            inference_ctx = inference_mode_fn(False)
        with inference_ctx:
            with torch.enable_grad():
                outputs = self.detection_model._predict_once(x)
        if isinstance(outputs, tuple):
            outputs = outputs[0]

        if outputs.ndim == 3:
            class_scores = outputs[:, 4:, :]
            if self.target_class_idx is None:
                score = class_scores.sum(dim=(1, 2))
            else:
                score = class_scores[:, self.target_class_idx, :].sum(dim=1)
        else:
            score = outputs.reshape(outputs.shape[0], -1).sum(dim=1)

        return score

    def _ensure_autograd_safe_state(self) -> None:
        """Clone inference-mode buffers so Captum can save them during backward."""
        is_inference = getattr(torch, "is_inference", None)
        if is_inference is None:
            return

        modules = getattr(self.detection_model, "model", None)
        if modules is None:
            return

        for module in modules:
            if not isinstance(module, Detect):
                continue
            anchors = getattr(module, "anchors", None)
            if isinstance(anchors, torch.Tensor) and is_inference(anchors):
                module.anchors = anchors.clone()
            strides = getattr(module, "strides", None)
            if isinstance(strides, torch.Tensor) and is_inference(strides):
                module.strides = strides.clone()

class YOLOGradCAM:
    def __init__(
        self,
        model_path,
        target_layer=None,
        target_class=None,
        cam_method: str = "gradcam",
        ig_steps: int = 50,
        draw_boxes: bool = False,
        occlusion_window: tuple[int, int] = (32, 32),
        occlusion_stride: tuple[int, int] = (16, 16),
        occlusion_baseline: float = 0.0,
        gradient_shap_samples: int = 25,
        gradient_shap_stdev: float = 0.1,
        deeplift_shap_samples: int = 5,
        lime_samples: int = 100,
        lime_grid_size: tuple[int, int] = (8, 8),
    ):
        """
        Initialize YOLO model and Grad-CAM
        
        Args:
            model_path: Path to the fine-tuned YOLO11n.pt model
            target_layer: Specific layer to target for Grad-CAM (optional)
            target_class: Class name or index to focus Grad-CAM on (optional)
            cam_method: Attribution method to use ('gradcam', 'guided_gradcam', 'integrated_gradients', 'occlusion',
                'gradient_shap', 'deeplift_shap', 'lime', 'attention', or 'none')
            ig_steps: Number of integration steps when using integrated gradients
            draw_boxes: Whether to render detector bounding boxes on the output frames
            occlusion_window: Spatial window (h, w) for occlusion sensitivity (used when cam_method is 'occlusion')
            occlusion_stride: Stride (h, w) for occlusion sliding window
            occlusion_baseline: Baseline fill value for occlusion patches
            gradient_shap_samples: Number of noisy samples for GradientShap (used when cam_method is 'gradient_shap')
            gradient_shap_stdev: Standard deviation of noise added in GradientShap sampling
            deeplift_shap_samples: Number of zero baselines averaged by DeepLiftShap (used when cam_method is 'deeplift_shap');
                higher values improve fidelity but linearly increase runtime.
            lime_samples: Number of perturbation samples for LIME (used when cam_method is 'lime')
            lime_grid_size: Tuple defining the (rows, cols) superpixel grid for LIME feature masking
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = YOLO(model_path)
        self.cam_method = cam_method.lower()
        allowed_methods = {
            "gradcam",
            "guided_gradcam",
            "integrated_gradients",
            "occlusion",
            "attention",
            "gradient_shap",
            "deeplift_shap",
            "lime",
            "none",
        }
        if self.cam_method not in allowed_methods:
            raise ValueError(
                "cam_method must be one of: 'gradcam', 'guided_gradcam', 'integrated_gradients', 'occlusion', "
                "'gradient_shap', 'deeplift_shap', 'lime', 'attention', or 'none'"
            )
        self.ig_steps = ig_steps
        if self.cam_method == "integrated_gradients" and self.ig_steps <= 0:
            raise ValueError("ig_steps must be a positive integer when using integrated gradients")
        if self.cam_method == "gradient_shap":
            if gradient_shap_samples <= 0:
                raise ValueError("gradient_shap_samples must be a positive integer when using gradient_shap method")
            if gradient_shap_stdev < 0:
                raise ValueError("gradient_shap_stdev must be non-negative")
        if self.cam_method == "deeplift_shap":
            if deeplift_shap_samples is None or deeplift_shap_samples < 2:
                raise ValueError(
                    "deeplift_shap_samples must be >= 2 when using cam_method='deeplift_shap' "
                    "(Captum requires a baseline distribution)."
                )
        if self.cam_method == "lime":
            if lime_samples <= 0:
                raise ValueError("lime_samples must be a positive integer when using lime method")
            if len(lime_grid_size) != 2 or lime_grid_size[0] <= 0 or lime_grid_size[1] <= 0:
                raise ValueError("lime_grid_size must be a tuple of positive integers (rows, cols)")
        self.draw_boxes = draw_boxes
        self.occlusion_window = occlusion_window
        self.occlusion_stride = occlusion_stride
        self.occlusion_baseline = occlusion_baseline
        self.gradient_shap_samples = gradient_shap_samples
        self.gradient_shap_stdev = gradient_shap_stdev
        self.deeplift_shap_samples = deeplift_shap_samples
        self.lime_samples = lime_samples
        self.lime_grid_size = lime_grid_size
        
        # Get the model's underlying PyTorch model
        self.pytorch_model = self.model.model
        self.target_class_idx = self._resolve_target_class(target_class)
        self.cam_model = _YOLOCaptumWrapper(self.pytorch_model, self.target_class_idx)
        
        # Move model to device and set to eval mode (but enable gradients)
        self.pytorch_model.to(self.device)
        self.pytorch_model.eval()
        self.cam_model.to(self.device)
        self.cam_model.eval()
        
        # Enable gradient computation for all parameters
        for param in self.pytorch_model.parameters():
            param.requires_grad = True

        self.attention_layers = [
            (name, module)
            for name, module in self.pytorch_model.named_modules()
            if isinstance(module, Attention)
        ]

        detect_idx, from_idxs = yolo_detect_sources(self.pytorch_model)
        p3_idx, p4_idx, p5_idx = from_idxs
        self._default_gradcam_layer = self.pytorch_model.model[p3_idx]

        self.gradcam = None
        self.guided_backprop = None
        self.integrated_gradients = None
        self.occlusion = None
        self.gradient_shap = None
        self.deeplift_shap = None
        self.lime = None
        self.target_layer = target_layer
        self.attention_module = None
        self.attention_handle = None
        self._attention_map = None
        self._lime_mask_cache: dict[tuple[int, int], torch.Tensor] = {}

        if self.cam_method == "none":
            self.target_layer = None
        elif self.cam_method in {"gradcam", "guided_gradcam"}:
            self.target_layer = self._resolve_gradcam_layer(target_layer)
            self.gradcam = LayerGradCam(forward_func=self.cam_model, layer=self.target_layer)
            self.guided_backprop = GuidedBackprop(self.cam_model) if self.cam_method == "guided_gradcam" else None
        elif self.cam_method == "integrated_gradients":
            self.integrated_gradients = IntegratedGradients(self.cam_model)
        elif self.cam_method == "occlusion":
            if len(self.occlusion_window) != 2 or len(self.occlusion_stride) != 2:
                raise ValueError("occlusion_window and occlusion_stride must be (height, width) tuples")
            if any(v <= 0 for v in (*self.occlusion_window, *self.occlusion_stride)):
                raise ValueError("occlusion_window and occlusion_stride values must be positive integers")
            self.occlusion = Occlusion(self.cam_model)
        elif self.cam_method == "gradient_shap":
            self.gradient_shap = GradientShap(self.cam_model)
        elif self.cam_method == "deeplift_shap":
            self.deeplift_shap = _StackAwareDeepLiftShap(self.cam_model)
            self._log_deeplift_runtime_hint()
        elif self.cam_method == "lime":
            self.lime = Lime(self.cam_model)
        elif self.cam_method == "attention":
            self.attention_module = self._resolve_attention_module(target_layer)
            self.attention_handle = self.attention_module.register_forward_hook(self._attention_forward_hook)
        else:
            raise AssertionError(f"Unhandled cam_method: {self.cam_method}")

    def _log_deeplift_runtime_hint(self) -> None:
        if self.cam_method != "deeplift_shap":
            return
        device_name = str(self.device)
        samples = self.deeplift_shap_samples
        print(
            f"DeepLiftShap configured with {samples} baseline samples on {device_name}. "
            "Expect roughly that many forward/backward passes per frame. "
            "Tune --deeplift-shap-samples for accuracy vs. throughput."
        )
        
    def _resolve_target_class(self, target_class):
        if target_class is None:
            return None

        names = self.model.names
        if isinstance(target_class, str):
            if isinstance(names, dict):
                for idx, name in names.items():
                    if name == target_class:
                        return int(idx)
            else:
                try:
                    return names.index(target_class)
                except ValueError:
                    pass
            raise ValueError(f"Unknown class name: {target_class}")

        if isinstance(target_class, int):
            if target_class < 0:
                raise ValueError("target_class must be non-negative")
            if isinstance(names, dict):
                max_idx = max(int(k) for k in names.keys())
                if target_class > max_idx:
                    raise ValueError(f"target_class index {target_class} exceeds available classes ({max_idx})")
            else:
                if target_class >= len(names):
                    raise ValueError(f"target_class index {target_class} exceeds available classes ({len(names) - 1})")
            return target_class

        raise TypeError("target_class must be None, int, or str")

    def _resolve_gradcam_layer(self, target_layer):
        if target_layer is None:
            if hasattr(self, "_default_gradcam_layer") and self._default_gradcam_layer is not None:
                return self._default_gradcam_layer
            # Fallback to penultimate module before detection head
            return self.pytorch_model.model[-2]

        if isinstance(target_layer, nn.Module):
            return target_layer

        if isinstance(target_layer, int):
            model_seq = getattr(self.pytorch_model, "model", None)
            if model_seq is None:
                raise ValueError("Cannot index target layer on model without 'model' attribute.")
            if target_layer < -len(model_seq) or target_layer >= len(model_seq):
                raise ValueError(f"target_layer index {target_layer} out of range for model with {len(model_seq)} layers")
            return model_seq[target_layer]

        if isinstance(target_layer, str):
            modules = dict(self.pytorch_model.named_modules())
            if target_layer not in modules:
                available = ", ".join(modules.keys())
                raise ValueError(f"Unknown target layer '{target_layer}'. Available layers: {available}")
            return modules[target_layer]

        raise TypeError("target_layer must be None, int, str, or nn.Module when using Grad-CAM methods")

    def _resolve_attention_module(self, target_layer):
        if not self.attention_layers:
            raise ValueError("Model does not contain attention modules to visualize.")

        if target_layer is None:
            return self.attention_layers[0][1]

        if isinstance(target_layer, Attention):
            return target_layer

        named = dict(self.attention_layers)
        if isinstance(target_layer, str):
            if target_layer not in named:
                available = ", ".join(named.keys())
                raise ValueError(f"Unknown attention layer '{target_layer}'. Available layers: {available}")
            return named[target_layer]

        if isinstance(target_layer, int):
            if target_layer < 0 or target_layer >= len(self.attention_layers):
                raise ValueError(
                    f"Attention layer index {target_layer} out of bounds (0-{len(self.attention_layers) - 1})"
                )
            return self.attention_layers[target_layer][1]

        raise TypeError("target_layer must be None, int, str, or an Attention module when using cam_method='attention'")

    def _attention_forward_hook(self, module, inputs, output):
        x = inputs[0]
        with torch.no_grad():
            B, C, H, W = x.shape
            N = H * W
            qkv = module.qkv(x)
            qkv = qkv.view(B, module.num_heads, module.key_dim * 2 + module.head_dim, N)
            q, k, v = qkv.split([module.key_dim, module.key_dim, module.head_dim], dim=2)

            # Compute attention: (B, heads, N, N)
            attn = (q.transpose(-2, -1) @ k) * module.scale
            attn = attn.softmax(dim=-1)

            h = getattr(self, "_head_index", None) 
            if h is not None:
                attn = attn[:, h, :, :]           # (B, N, N)
            else:
                attn = attn.mean(dim=1)           # (B, N, N)  # fallback: mean over heads

            # >>> Pool over queries
            pool = getattr(self, "_query_pool", "max")  # "mean" | "max" | int index
            if pool == "max":
                attn_map = attn.max(dim=1).values       # (B, N)
            elif isinstance(pool, int):                  # specific query index
                q_idx = max(0, min(attn.shape[1]-1, pool))
                attn_map = attn[:, q_idx, :]            # (B, N)
            else:  # "mean"
                attn_map = attn.mean(dim=1)             # (B, N)

            self._attention_map = attn_map.view(B, H, W).detach().cpu()

    def _get_lime_mask(self, height: int, width: int) -> torch.Tensor:
        key = (height, width)
        mask = self._lime_mask_cache.get(key)
        if mask is None:
            grid_h, grid_w = self.lime_grid_size
            y_edges = np.linspace(0, height, grid_h + 1, dtype=int)
            x_edges = np.linspace(0, width, grid_w + 1, dtype=int)
            mask_np = np.zeros((height, width), dtype=np.int64)
            idx = 0
            for i in range(grid_h):
                y0, y1 = y_edges[i], y_edges[i + 1]
                for j in range(grid_w):
                    x0, x1 = x_edges[j], x_edges[j + 1]
                    mask_np[y0:y1, x0:x1] = idx
                    idx += 1
            mask = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(self.device)
            self._lime_mask_cache[key] = mask
        return mask


    def __del__(self):
        if getattr(self, "attention_handle", None):
            self.attention_handle.remove()
    
    def set_target_class(self, target_class):
        """Update the target class for subsequent attribution calls."""
        self.target_class_idx = self._resolve_target_class(target_class)
        self.cam_model.target_class_idx = self.target_class_idx
    
    def process_frame(self, frame):
        """
        Process a single frame and generate an attribution heatmap
        
        Args:
            frame: Input frame (BGR format from OpenCV)
            
        Returns:
            gradcam_frame: Frame with Grad-CAM overlay
            detections: YOLO detection results
        """
        results = self.process_frames([frame])
        if not results:
            return frame.copy(), None
        return results[0]

    def process_frames(self, frames: Iterable[np.ndarray] | np.ndarray) -> List[tuple[np.ndarray, object]]:
        """
        Process multiple frames in a batch to generate attribution overlays.

        Args:
            frames: Iterable of BGR frames (np.ndarray) with identical spatial size.

        Returns:
            List of tuples (gradcam_frame, detections) for each input frame.
        """
        frame_list = self._to_frame_list(frames)
        if not frame_list:
            return []

        if self.cam_method == "none":
            gradcam_frames = [frame.copy() for frame in frame_list]
        else:
            rgb_normalized = [self._to_normalized_rgb(frame) for frame in frame_list]
            input_tensor = self._build_input_tensor(rgb_normalized)

            try:
                heatmaps = self._compute_heatmaps(input_tensor, frame_list)
                gradcam_frames = self._render_heatmaps(rgb_normalized, heatmaps, frame_list)
            except Exception as exc:
                print(f"XAI error: {exc}")
                import traceback

                traceback.print_exc()
                gradcam_frames = [frame.copy() for frame in frame_list]

        results_list = self._run_detector(frame_list)
        return self._attach_detections(gradcam_frames, results_list)

    def _requires_grad_input(self) -> bool:
        return self.cam_method in {
            "gradcam",
            "guided_gradcam",
            "integrated_gradients",
            "gradient_shap",
            "deeplift_shap",
        }

    def _to_frame_list(self, frames: Iterable[np.ndarray] | np.ndarray) -> List[np.ndarray]:
        if frames is None:
            return []

        if isinstance(frames, np.ndarray):
            if frames.ndim == 4:
                return [frame for frame in frames]
            return [frames]

        if isinstance(frames, Sequence):
            return list(frames)

        return list(frames)

    def _to_normalized_rgb(self, frame: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return rgb.astype(np.float32) / 255.0

    def _build_input_tensor(self, rgb_normalized: Sequence[np.ndarray]) -> torch.Tensor:
        tensors = [
            torch.from_numpy(frame.transpose(2, 0, 1)).to(self.device).float()
            for frame in rgb_normalized
        ]
        input_tensor = torch.stack(tensors, dim=0)
        input_tensor.requires_grad_(self._requires_grad_input())
        return input_tensor

    def _compute_heatmaps(self, input_tensor: torch.Tensor, frame_list: Sequence[np.ndarray]) -> np.ndarray | None:
        if self.cam_method == "none":
            return None

        if self.cam_method in {"gradcam", "guided_gradcam"}:
            attributions = self.gradcam.attribute(input_tensor, relu_attributions=True)
            attributions = attributions.mean(dim=1, keepdim=True)
            attributions = LayerAttribution.interpolate(attributions, input_tensor.shape[-2:])
            heatmaps = attributions.squeeze(1).detach().cpu().numpy()
            heatmaps = np.maximum(heatmaps, 0)

            if self.cam_method == "guided_gradcam":
                guided_attr = self.guided_backprop.attribute(input_tensor).detach().cpu().numpy()
                guided_maps = np.maximum(guided_attr, 0).mean(axis=1)
                heatmaps = heatmaps * guided_maps
            return heatmaps

        if self.cam_method == "integrated_gradients":
            baseline = torch.zeros_like(input_tensor)
            attributions = self.integrated_gradients.attribute(
                input_tensor,
                baselines=baseline,
                n_steps=self.ig_steps,
            )
            return attributions.abs().mean(dim=1).detach().cpu().numpy()

        if self.cam_method == "occlusion":
            channels = input_tensor.shape[1]
            sliding_window = (channels, int(self.occlusion_window[0]), int(self.occlusion_window[1]))
            strides = (channels, int(self.occlusion_stride[0]), int(self.occlusion_stride[1]))
            attributions = self.occlusion.attribute(
                input_tensor,
                strides=strides,
                sliding_window_shapes=sliding_window,
                baselines=self.occlusion_baseline,
            )
            heatmaps = attributions.mean(dim=1).detach().cpu().numpy()
            return np.maximum(heatmaps, 0)

        if self.cam_method == "gradient_shap":
            baseline = torch.zeros_like(input_tensor)
            attributions = self.gradient_shap.attribute(
                input_tensor,
                baselines=baseline,
                n_samples=self.gradient_shap_samples,
                stdevs=float(self.gradient_shap_stdev),
            )
            return attributions.abs().mean(dim=1).detach().cpu().numpy()

        if self.cam_method == "deeplift_shap":
            baseline_shape = (int(self.deeplift_shap_samples),) + tuple(input_tensor.shape[1:])
            baseline = torch.zeros(baseline_shape, dtype=input_tensor.dtype, device=self.device)
            attributions = self.deeplift_shap.attribute(
                input_tensor,
                baselines=baseline,
            )
            return attributions.abs().mean(dim=1).detach().cpu().numpy()

        if self.cam_method == "lime":
            baseline_all = torch.zeros_like(input_tensor)
            heatmap_list = []
            for idx, frame in enumerate(frame_list):
                single_input = input_tensor[idx : idx + 1]
                baseline = baseline_all[idx : idx + 1]
                h, w = frame.shape[:2]
                feature_mask = self._get_lime_mask(h, w)
                attributions = self.lime.attribute(
                    single_input,
                    baselines=baseline,
                    feature_mask=feature_mask,
                    n_samples=self.lime_samples,
                    perturbations_per_eval=1,
                )
                heatmap_list.append(attributions.abs().mean(dim=1).squeeze(0).detach().cpu().numpy())
            return np.stack(heatmap_list, axis=0)

        if self.cam_method == "attention":
            return self._compute_attention_heatmaps(input_tensor, frame_list)

        return None

    def _compute_attention_heatmaps(
        self,
        input_tensor: torch.Tensor,
        frame_list: Sequence[np.ndarray],
    ) -> np.ndarray:
        self._attention_map = None
        with torch.no_grad():
            _ = self.pytorch_model._predict_once(input_tensor.clone())
        if self._attention_map is None:
            raise RuntimeError("Attention map was not captured for the specified layer.")

        attention_maps = self._attention_map.detach().cpu().numpy()
        heatmaps = []
        for idx, attn in enumerate(attention_maps):
            attn = np.maximum(attn, 0)
            attn_resized = cv2.resize(
                attn,
                (frame_list[idx].shape[1], frame_list[idx].shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )
            heatmaps.append(attn_resized.astype(np.float32))
        return np.stack(heatmaps, axis=0)

    def _render_heatmaps(
        self,
        rgb_normalized: Sequence[np.ndarray],
        heatmaps: np.ndarray | None,
        frame_list: Sequence[np.ndarray],
    ) -> List[np.ndarray]:
        if heatmaps is None or len(heatmaps) == 0:
            return [frame.copy() for frame in frame_list]

        gradcam_frames: List[np.ndarray] = []
        for idx, heatmap in enumerate(heatmaps):
            heatmap_norm = self._normalize_heatmap(heatmap)
            gradcam_rgb = _overlay_heatmap_on_image(rgb_normalized[idx], heatmap_norm)
            gradcam_frame = cv2.cvtColor(gradcam_rgb, cv2.COLOR_RGB2BGR)
            gradcam_frames.append(gradcam_frame)
        return gradcam_frames

    def _normalize_heatmap(self, heatmap: np.ndarray) -> np.ndarray:
        heatmap = heatmap.astype(np.float32)
        max_val = float(heatmap.max())
        min_val = float(heatmap.min())
        if max_val > min_val:
            return (heatmap - min_val) / (max_val - min_val + 1e-8)
        return np.zeros_like(heatmap, dtype=np.float32)

    def _run_detector(self, frame_list: Sequence[np.ndarray]) -> List[object]:
        results_batch = self.model(frame_list, verbose=False)
        if isinstance(results_batch, (list, tuple)):
            return list(results_batch)
        return [results_batch]

    def _attach_detections(
        self,
        gradcam_frames: Sequence[np.ndarray],
        results_list: Sequence[object],
    ) -> List[tuple[np.ndarray, object]]:
        processed: List[tuple[np.ndarray, object]] = []
        for frame, result in zip(gradcam_frames, results_list):
            annotated = self._draw_detections(frame, result) if self.draw_boxes else frame
            processed.append((annotated, result))
        return processed

    def _draw_detections(self, frame: np.ndarray, result: Any) -> np.ndarray:
        if not hasattr(result, "boxes"):
            return frame

        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return frame

        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = self._format_detection_label(cls, conf)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
        return frame

    def _format_detection_label(self, cls_idx: int, confidence: float) -> str:
        names = self.model.names
        if isinstance(names, dict):
            cls_name = names.get(cls_idx, str(cls_idx))
        elif isinstance(names, (list, tuple)):
            cls_name = names[cls_idx] if 0 <= cls_idx < len(names) else str(cls_idx)
        else:
            cls_name = str(cls_idx)
        return f"{cls_name} {confidence:.2f}"


class VideoProcessor:
    """Run a video through YOLOGradCAM and handle batching, display, and IO."""

    def __init__(
        self,
        gradcam: YOLOGradCAM,
        config: VideoProcessingConfig,
        progress_factory: Callable[[int], Any] | None = None,
    ):
        if config.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

        self.gradcam = gradcam
        self.config = config
        self._progress_factory = progress_factory
        self._stopped = False
        self._window_name = "YOLO Grad-CAM"
        self._total_processing_time = 0.0
        self._processed_frames = 0

    def run(self) -> None:
        cap = cv2.VideoCapture(self.config.video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {self.config.video_path}")

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")

        output_path = self.config.resolve_output_path(self.gradcam.cam_method)
        writer = self._init_writer(output_path, fps, width, height)

        with ExitStack() as exit_stack:
            progress = self._init_progress_tracker(total_frames, exit_stack)
            buffer: List[np.ndarray] = []
            frame_count = 0

            try:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    buffer.append(frame)
                    if len(buffer) < self.config.batch_size:
                        continue

                    frame_count += self._handle_batch(buffer, writer, progress)
                    buffer.clear()
                    if self._stopped:
                        break

                if buffer and not self._stopped:
                    frame_count += self._handle_batch(buffer, writer, progress)
            finally:
                cap.release()
                if writer:
                    writer.release()
                if self.config.display:
                    cv2.destroyAllWindows()

        print(f"\nProcessed {frame_count} frames")

        if self._processed_frames:
            avg_sec = self._total_processing_time / self._processed_frames
            total_sec = self._total_processing_time
            avg_ms = avg_sec * 1000.0
            print(
                f"Average processing time per frame ({self.gradcam.cam_method}): "
                f"{avg_ms:.2f} ms ({total_sec:.2f}s over {self._processed_frames} frames)"
            )
        if output_path:
            print(f"Output saved to: {output_path}")

    def _handle_batch(
        self,
        frames: Sequence[np.ndarray],
        writer: cv2.VideoWriter | None,
        progress: Any | None,
    ) -> int:
        start_time = time.perf_counter()
        processed_batch = self.gradcam.process_frames(list(frames))
        elapsed = time.perf_counter() - start_time
        batch_size = len(processed_batch)

        if batch_size:
            self._total_processing_time += elapsed
            self._processed_frames += batch_size

        if progress:
            update_fn = getattr(progress, "update", None)
            if callable(update_fn):
                update_fn(batch_size)

        for gradcam_frame, _ in processed_batch:
            if writer:
                writer.write(gradcam_frame)
            if self.config.display and self._display_frame(gradcam_frame):
                self._stopped = True
                break

        return batch_size

    def _init_writer(
        self,
        output_path: str | None,
        fps: int,
        width: int,
        height: int,
    ) -> cv2.VideoWriter | None:
        if not output_path:
            return None

        writer = None
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer  = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if writer is None:
            raise ValueError(
                f"Cannot open video writer with codecs mp4v for {output_path}"
            )
        return writer

    def _init_progress_tracker(
        self, total_frames: int, exit_stack: ExitStack
    ):
        if self._progress_factory:
            candidate = self._progress_factory(total_frames)
            if candidate is None:
                return None

            if hasattr(candidate, "__enter__") and hasattr(candidate, "__exit__"):
                return exit_stack.enter_context(candidate)

            close_fn = getattr(candidate, "close", None)
            if callable(close_fn):
                exit_stack.callback(close_fn)
            return candidate

        if tqdm:
            progress_bar = tqdm(total=total_frames, desc="Processing frames", unit="frame")
            exit_stack.callback(progress_bar.close)
            return progress_bar

        return None

    def _display_frame(self, frame: np.ndarray) -> bool:
        cv2.imshow(self._window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\nStopped by user")
            return True
        return False

def process_video(
    video_path,
    model_path,
    output_path=None,
    display=True,
    target_class=None,
    cam_method: str = "gradcam",
    ig_steps: int = 50,
    target_layer=None,
    draw_boxes: bool = False,
    occlusion_window: tuple[int, int] = (32, 32),
    occlusion_stride: tuple[int, int] = (16, 16),
    occlusion_baseline: float = 0.0,
    gradient_shap_samples: int = 25,
    gradient_shap_stdev: float = 0.1,
    deeplift_shap_samples: int = 5,
    lime_samples: int = 100,
    lime_grid_size: tuple[int, int] = (8, 8),
    batch_size: int = 1,
    attention_head: int | None = None,
    attention_pool: str | int = "max",
    progress_factory: Callable[[int], Any] | None = None,
):
    """
    Process a video stream and generate explainability overlays for each frame.

    Args:
        video_path: Path to input video.
        model_path: Path to fine-tuned YOLO model weights.
        output_path: Optional output path (file or stem) for rendered video.
        display: Whether to display frames during processing.
        target_class: Optional class name or index focus for explanations.
        cam_method: Attribution method ('gradcam', 'guided_gradcam', 'integrated_gradients', 'occlusion',
            'gradient_shap', 'deeplift_shap', 'lime', 'attention', or 'none').
        ig_steps: Integration steps for integrated gradients.
        target_layer: Optional layer or module reference used by Grad-CAM or attention.
        draw_boxes: Render detector bounding boxes on overlays when True.
        occlusion_window: Sliding window (h, w) for occlusion sensitivity.
        occlusion_stride: Stride (h, w) for occlusion sliding window.
        occlusion_baseline: Baseline fill value for occlusion patches.
        gradient_shap_samples: Number of samples for GradientShap when cam_method='gradient_shap'.
        gradient_shap_stdev: Noise standard deviation for GradientShap sampling.
        deeplift_shap_samples: Number of zero baselines averaged by DeepLiftShap when cam_method='deeplift_shap'. Higher
            values improve fidelity but linearly increase runtime.
        lime_samples: Number of samples for LIME when cam_method='lime'.
        lime_grid_size: Grid (rows, cols) defining superpixels for LIME.
        batch_size: Number of frames to process simultaneously for GPU parallelism.
        attention_head: Specific attention head index when cam_method='attention' (default averages over heads).
        attention_pool: Pooling strategy for attention queries ('max', 'mean', or int for specific query index).
        progress_factory: Optional callable invoked with the total frame count that returns a progress
            tracker object (e.g., a tqdm or marimo progress bar). The returned object must expose an
            `update(increment)` method. If it is a context manager, it will automatically be closed.
    """
    config = VideoProcessingConfig(
        video_path=video_path,
        output_path=output_path,
        display=display,
        batch_size=batch_size,
    )

    yolo_gradcam = YOLOGradCAM(
        model_path,
        target_layer=target_layer,
        target_class=target_class,
        cam_method=cam_method,
        ig_steps=ig_steps,
        draw_boxes=draw_boxes,
        occlusion_window=occlusion_window,
        occlusion_stride=occlusion_stride,
        occlusion_baseline=occlusion_baseline,
        gradient_shap_samples=gradient_shap_samples,
        gradient_shap_stdev=gradient_shap_stdev,
        deeplift_shap_samples=deeplift_shap_samples,
        lime_samples=lime_samples,
        lime_grid_size=lime_grid_size,
    )

    # Configure optional attention parameters for visualisation flexibility.
    yolo_gradcam._head_index = attention_head
    yolo_gradcam._query_pool = attention_pool

    processor = VideoProcessor(
        yolo_gradcam,
        config,
        progress_factory=progress_factory,
    )
    processor.run()


def _maybe_parse_int(value: str | None):
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return value


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate Grad-CAM style explainability overlays for YOLO videos.")
    parser.add_argument("--video-path", required=True, help="Input video to analyse.")
    parser.add_argument("--model-path", required=True, help="Path to YOLO weights.")
    parser.add_argument("--output-path", help="Optional output path (file or stem) for the rendered video.")
    parser.add_argument(
        "--xai-method",
        default="gradcam",
        choices=[
            "gradcam",
            "guided_gradcam",
            "integrated_gradients",
            "occlusion",
            "gradient_shap",
            "deeplift_shap",
            "lime",
            "attention",
            "none",
        ],
        help="Attribution method to use (use 'none' for pass-through with no overlays).",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Number of frames to process per batch.")
    parser.add_argument("--draw-boxes", action="store_true", help="Draw YOLO detections on output frames.")
    parser.add_argument("--no-display", action="store_true", help="Disable live OpenCV preview.")
    parser.add_argument("--target-class", help="Class name or index to focus on.")
    parser.add_argument("--target-layer", help="Layer name or index for Grad-CAM/attention.")
    parser.add_argument("--ig-steps", type=int, default=50, help="Integration steps for Integrated Gradients.")
    parser.add_argument("--occlusion-window", type=int, nargs=2, default=(32, 32), metavar=("H", "W"))
    parser.add_argument("--occlusion-stride", type=int, nargs=2, default=(16, 16), metavar=("H", "W"))
    parser.add_argument("--occlusion-baseline", type=float, default=0.0, help="Fill value for occlusion patches.")
    parser.add_argument("--gradient-shap-samples", type=int, default=25, help="Samples for GradientShap.")
    parser.add_argument("--gradient-shap-stdev", type=float, default=0.1, help="Noise std for GradientShap sampling.")
    parser.add_argument(
        "--deeplift-shap-samples",
        type=int,
        default=5,
        help="Baselines averaged for DeepLiftShap (>=2). Larger values improve fidelity but slow down roughly linearly.",
    )
    parser.add_argument("--lime-samples", type=int, default=100, help="Perturbation samples for LIME.")
    parser.add_argument("--lime-grid-size", type=int, nargs=2, default=(8, 8), metavar=("ROWS", "COLS"))
    parser.add_argument("--attention-head", type=int, help="Attention head index when using --xai-method attention.")
    parser.add_argument(
        "--attention-pool",
        default="max",
        help="Attention query pooling strategy: 'max', 'mean', or an integer index.",
    )

    args = parser.parse_args()

    target_class = _maybe_parse_int(args.target_class)
    target_layer = _maybe_parse_int(args.target_layer)
    attention_pool: str | int
    if isinstance(args.attention_pool, str) and args.attention_pool.lstrip("-").isdigit():
        attention_pool = int(args.attention_pool)
    else:
        attention_pool = args.attention_pool

    try:
        process_video(
            video_path=args.video_path,
            model_path=args.model_path,
            output_path=args.output_path,
            display=not args.no_display,
            target_class=target_class,
            cam_method=args.xai_method,
            ig_steps=args.ig_steps,
            target_layer=target_layer,
            draw_boxes=args.draw_boxes,
            occlusion_window=tuple(args.occlusion_window),
            occlusion_stride=tuple(args.occlusion_stride),
            occlusion_baseline=args.occlusion_baseline,
            gradient_shap_samples=args.gradient_shap_samples,
            gradient_shap_stdev=args.gradient_shap_stdev,
            deeplift_shap_samples=args.deeplift_shap_samples,
            lime_samples=args.lime_samples,
            lime_grid_size=tuple(args.lime_grid_size),
            batch_size=args.batch_size,
            attention_head=args.attention_head,
            attention_pool=attention_pool,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")


if __name__ == "__main__":
    main()


# Example usage:
# python -m scripts.gradcam_video \
#     --video-path ../videos/drive_session-0001_exp-0000.mp4 \
#     --model-path ../models/unified_yolov11.pt \
#     --output-path ../xai-analysis/xai_videos/output.mp4