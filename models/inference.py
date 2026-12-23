"""Inference engine foundation for SmokeNet-Lite (single-load, CUDA/CPU, FP32/FP16)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn

from models.cnn_model import SmokeNetLite
from models.model_config import SmokeNetConfig, load_model_config
from utils.gpu_utils import select_device
from utils.image_utils import letterbox_resize, reconstruct_from_letterbox
from utils.logger import get_app_logger
from utils.model_utils import load_model_checkpoint

logger = get_app_logger()


@dataclass
class InferenceResult:
    """Output container holding enhanced image and genuine runtime telemetry."""

    image: np.ndarray
    device: str
    precision: str
    latency_ms: float
    input_shape: tuple[int, ...]
    output_shape: tuple[int, ...]
    gpu_memory_allocated_mb: Optional[float]
    gpu_memory_reserved_mb: Optional[float]
    trained: bool

    def metrics_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("image", None)
        return d


class SmokeInferenceEngine:
    """Loads SmokeNet-Lite once, reuses it, and runs aspect-preserving inference."""

    def __init__(
        self,
        config: Optional[SmokeNetConfig] = None,
        checkpoint_path: Optional[str | Path] = None,
    ) -> None:
        self.config = config or load_model_config()
        self.device = select_device(
            preferred=self.config.device_mode,
            enable_gpu=(self.config.device_mode != "cpu"),
        )
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.model: Optional[SmokeNetLite] = None
        self.trained: bool = False

    def initialize_model(self, allow_untrained: bool = False) -> SmokeNetLite:
        """Initialize and cache the model once on the selected device."""
        if self.model is not None:
            return self.model

        if self.checkpoint_path is not None and self.checkpoint_path.is_file():
            model, meta = load_model_checkpoint(
                self.checkpoint_path,
                device=self.device,
                expected_config=self.config,
            )
            self.model = model
            self.trained = bool(meta.get("trained", False))
            return self.model

        if not allow_untrained:
            raise RuntimeError(
                "No trained SmokeNet-Lite checkpoint found. Pass allow_untrained=True only for architecture testing."
            )

        self.model = SmokeNetLite(config=self.config).to(self.device)
        self.model.eval()
        self.trained = False
        return self.model

    def _resolve_fp16(self) -> bool:
        if self.device != "cuda":
            return False
        mode = self.config.precision_mode.lower()
        if mode == "fp16":
            return True
        if mode == "fp32":
            return False
        # 'auto': only enable FP16 on GPUs with Tensor Cores (avoid GTX 16xx / pre-Turing)
        try:
            major, minor = torch.cuda.get_device_capability(0)
            name = torch.cuda.get_device_name(0).upper()
            if "GTX 16" in name or (major, minor) < (7, 5):
                return False
            return True
        except Exception:
            return False

    def preprocess_rgb(self, image_rgb: np.ndarray) -> tuple[torch.Tensor, Any]:
        """Validate RGB NumPy image, preserve aspect ratio via letterbox, and convert to tensor."""
        if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.size == 0:
            raise ValueError("Input image must be a non-empty NumPy array.")
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected 3-channel RGB image (H, W, 3), got shape {image_rgb.shape}.")

        padded, meta = letterbox_resize(
            image_rgb,
            target_width=self.config.input_width,
            target_height=self.config.input_height,
        )
        arr = padded.astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device), meta

    @staticmethod
    def postprocess_rgb(output_tensor: torch.Tensor, meta: Any) -> np.ndarray:
        """Convert [0, 1] output tensor back to uint8 RGB image at original resolution."""
        out_np = output_tensor.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).float().cpu().numpy()
        out_uint8 = (out_np * 255.0).round().astype(np.uint8)
        return reconstruct_from_letterbox(out_uint8, meta)

    def infer_rgb(
        self,
        image_rgb: np.ndarray,
        allow_untrained: bool = False,
    ) -> InferenceResult:
        """Run single-image inference preserving original RGB spatial dimensions."""
        model = self.initialize_model(allow_untrained=allow_untrained)
        use_fp16 = self._resolve_fp16()
        precision_label = "fp16" if use_fp16 else "fp32"

        start = time.perf_counter()
        inp_tensor, meta = self.preprocess_rgb(image_rgb)

        with torch.inference_mode():
            if use_fp16:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    out_tensor = model(inp_tensor)
            else:
                out_tensor = model(inp_tensor)
            if self.device == "cuda":
                torch.cuda.synchronize()

        restored_rgb = self.postprocess_rgb(out_tensor, meta)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        alloc_mb: Optional[float] = None
        res_mb: Optional[float] = None
        if self.device == "cuda":
            alloc_mb = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 3)
            res_mb = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 3)

        return InferenceResult(
            image=restored_rgb,
            device=self.device,
            precision=precision_label,
            latency_ms=latency_ms,
            input_shape=image_rgb.shape,
            output_shape=restored_rgb.shape,
            gpu_memory_allocated_mb=alloc_mb,
            gpu_memory_reserved_mb=res_mb,
            trained=self.trained,
        )


def run_model_inference(
    model: nn.Module,
    frame_bgr: np.ndarray,
    device: str = "cpu",
    use_fp16: bool = False,
) -> np.ndarray:
    """Compatibility helper used by backend ModelService on BGR OpenCV frames."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Input frame is empty.")

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.inference_mode():
        if use_fp16 and device == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                output = model(tensor)
        else:
            output = model(tensor)

    out_np = output.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).float().cpu().numpy()
    out_uint8 = (out_np * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out_uint8, cv2.COLOR_RGB2BGR)
