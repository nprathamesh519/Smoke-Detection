"""Single-load CNN model service with FP32 default, GPU/VRAM guards, and OOM recovery."""

from __future__ import annotations

import gc
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from backend.config import PROJECT_ROOT, AppSettings, get_settings
from utils.gpu_utils import select_device
from utils.logger import get_backend_logger

logger = get_backend_logger()


class CudaInferenceError(RuntimeError):
    """Raised when CUDA inference fails (e.g., OOM) without crashing the backend."""


class ModelService:
    """Loads SmokeNet-Lite once, keeps optimizer states unloaded, and protects GPU memory."""

    def __init__(self, settings: Optional[AppSettings] = None) -> None:
        self.settings = settings or get_settings()
        self.checkpoint_path = self._resolve_checkpoint_path(self.settings.model.checkpoint_path)
        self.device = self._select_safe_device()
        self._model: Optional[Any] = None
        self._loaded: bool = False
        self._load_error: Optional[str] = None
        self._last_gpu_error: Optional[str] = None
        self._load_count: int = 0
        self._load_time_ms: Optional[float] = None
        self._checkpoint_meta: Dict[str, Any] = {}
        self._param_summary: Dict[str, Any] = {}
        self._enhancement_enabled: bool = bool(self.settings.processing.enhancement_enabled)
        self._lock = threading.Lock()

    def _select_safe_device(self) -> str:
        """Select CUDA only when available and free VRAM exceeds minimum threshold; else CPU."""
        candidate = select_device(
            preferred=self.settings.model.device,
            enable_gpu=self.settings.processing.enable_gpu,
        )
        if candidate != "cuda":
            return "cpu"
        try:
            import torch  # noqa: WPS433

            free_bytes, _ = torch.cuda.mem_get_info(0)
            free_mb = free_bytes / (1024 ** 2)
            min_mb = float(self.settings.model.min_free_vram_mb)
            if free_mb < min_mb:
                logger.warning(
                    "Free CUDA VRAM (%.1f MB) below threshold (%.1f MB); falling back to CPU.",
                    free_mb,
                    min_mb,
                )
                return "cpu"
            return "cuda"
        except Exception as exc:
            logger.warning("CUDA VRAM check failed (%s); falling back to CPU.", exc)
            return "cpu"

    def _resolve_checkpoint_path(self, raw_path: str | Path) -> Path:
        candidate = Path(raw_path)
        resolved = candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
        if resolved.is_file():
            return resolved
        best_pth = (PROJECT_ROOT / "checkpoints" / "best_model.pth").resolve()
        if best_pth.is_file():
            return best_pth
        return resolved

    def _is_training_active(self) -> bool:
        marker = (PROJECT_ROOT / "checkpoints" / ".training_in_progress").resolve()
        return marker.is_file()

    @property
    def enhancement_enabled(self) -> bool:
        return self._enhancement_enabled

    def set_enhancement_enabled(self, enabled: bool) -> bool:
        self._enhancement_enabled = bool(enabled)
        return self._enhancement_enabled

    @property
    def precision(self) -> str:
        raw = (self.settings.model.precision or "fp32").strip().lower()
        if (
            raw == "fp16"
            and self.settings.processing.enable_fp16
            and self.device == "cuda"
        ):
            return "fp16"
        return "fp32"

    def validate_checkpoint_path(self) -> bool:
        """Return True only when a genuine non-empty checkpoint file exists."""
        self.checkpoint_path = self._resolve_checkpoint_path(self.settings.model.checkpoint_path)
        return self.checkpoint_path.is_file() and self.checkpoint_path.stat().st_size > 0

    def load_model(self) -> bool:
        """Load trained weights ONCE on startup; never load optimizer state or fake weights."""
        with self._lock:
            if self._loaded and self._model is not None:
                return True

            self._load_error = None
            if not self.validate_checkpoint_path():
                self._model = None
                self._loaded = False
                self._load_error = "Checkpoint file missing"
                logger.info(
                    "No trained CNN weights found at %s; model_status=NOT_TRAINED (MODEL_NOT_READY).",
                    self.checkpoint_path,
                )
                return False

            t0 = time.perf_counter()
            payload = None
            try:
                import torch  # noqa: WPS433
                from models.cnn_model import SmokeNetLite  # noqa: WPS433
                from models.model_config import SmokeNetConfig  # noqa: WPS433
                from utils.model_utils import validate_checkpoint_payload  # noqa: WPS433

                payload = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
                if not isinstance(payload, dict):
                    raise ValueError("Invalid checkpoint payload: expected dictionary.")

                if "model_state_dict" in payload:
                    payload.pop("optimizer_state_dict", None)
                    payload.pop("scheduler_state_dict", None)
                    validate_checkpoint_payload(payload)
                    meta = payload.get("checkpoint_metadata", {})
                    if not meta.get("trained", False):
                        self._model = None
                        self._loaded = False
                        self._load_error = "Checkpoint is marked untrained"
                        logger.warning("Checkpoint %s is marked untrained; ignoring.", self.checkpoint_path)
                        return False

                    cfg = SmokeNetConfig(**payload["model_config"])
                    model = SmokeNetLite(config=cfg)
                    model.load_state_dict(payload["model_state_dict"], strict=True)
                    self._checkpoint_meta = {
                        "epoch": payload.get("epoch", meta.get("epoch")),
                        "trained": True,
                        "model_name": cfg.name,
                    }
                else:
                    model = SmokeNetLite()
                    state_dict = payload["state_dict"] if "state_dict" in payload else payload
                    model.load_state_dict(state_dict, strict=True)
                    self._checkpoint_meta = {"epoch": None, "trained": True, "model_name": "SmokeNet-Lite"}

                model.to(self.device)
                model.eval()
                if self.device == "cuda":
                    import torch

                    torch.backends.cudnn.benchmark = True
                for param in model.parameters():
                    param.requires_grad_(False)

                self._model = model
                self._loaded = True
                self._load_count += 1
                self._load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._param_summary = model.parameter_summary()
                self._last_gpu_error = None
                logger.info(
                    "Loaded SmokeNet-Lite weights once from %s onto %s (%s) in %.2f ms.",
                    self.checkpoint_path,
                    self.device,
                    self.precision,
                    self._load_time_ms,
                )
                return True
            except Exception as exc:
                self._model = None
                self._loaded = False
                self._load_error = str(exc)
                logger.error("Failed to load CNN checkpoint %s: %s", self.checkpoint_path, exc)
                return False
            finally:
                del payload
                gc.collect()
                try:
                    import torch  # noqa: WPS433

                    if self.device == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def prepare_inference(self) -> bool:
        """Ensure model is loaded in memory before inference without redundant reloads."""
        if self._loaded and self._model is not None:
            return True
        return self.load_model()

    def infer_rgb_tensor(self, tensor_rgb: Any) -> tuple[Any, float]:
        """Run forward inference on a preprocessed (1, 3, H, W) tensor; returns (output_hwc_cpu, infer_ms)."""
        if not self._loaded or self._model is None:
            raise RuntimeError("MODEL_NOT_READY: Trained SmokeNet-Lite checkpoint is not loaded.")

        import torch  # noqa: WPS433

        use_fp16 = self.precision == "fp16"
        t_start = time.perf_counter()
        inp = None
        out = None
        try:
            with torch.inference_mode():
                inp = tensor_rgb.to(self.device, non_blocking=(self.device == "cuda"))
                if use_fp16:
                    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                        out = self._model(inp)
                else:
                    out = self._model(inp)
                if self.device == "cuda":
                    torch.cuda.synchronize()
                out_cpu = out.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).float().cpu()
            infer_ms = (time.perf_counter() - t_start) * 1000.0
            self._last_gpu_error = None
            return out_cpu, infer_ms
        except Exception as exc:
            err_msg = str(exc)
            is_cuda_err = self.device == "cuda" and (
                "out of memory" in err_msg.lower()
                or "cuda" in type(exc).__name__.lower()
                or "cuda" in err_msg.lower()
            )
            if self.device == "cuda":
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            if is_cuda_err:
                self._last_gpu_error = err_msg
                logger.error("CUDA inference error (server preserved): %s", err_msg)
                raise CudaInferenceError(f"GPU_ERROR: {err_msg}") from exc
            raise
        finally:
            del inp, out

    def enhance_frame(self, frame_256: np.ndarray) -> np.ndarray:
        """Run CNN inference on a preprocessed BGR frame (compatible with Phase 1 callers)."""
        if not self._loaded or self._model is None:
            raise RuntimeError(
                "CNN model is NOT_TRAINED (MODEL_NOT_READY). Live smoke enhancement requires a trained checkpoint."
            )
        import cv2  # noqa: WPS433
        import torch  # noqa: WPS433

        if frame_256 is None or frame_256.size == 0:
            raise ValueError("Input frame is empty.")
        rgb = cv2.cvtColor(frame_256, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).unsqueeze(0)
        try:
            out_hwc, _ = self.infer_rgb_tensor(tensor)
            out_uint8 = (out_hwc.numpy() * 255.0).round().astype(np.uint8)
            return cv2.cvtColor(out_uint8, cv2.COLOR_RGB2BGR)
        finally:
            del tensor

    def get_status(self) -> Dict[str, Any]:
        """Return Phase 1-5 compatible status fields plus genuine load state."""
        if self._is_training_active():
            return {
                "model_status": "TRAINING",
                "trained": False,
                "loaded": False,
                "checkpoint_path": str(self.checkpoint_path),
                "checkpoint_exists": self.validate_checkpoint_path(),
                "device": self.device,
                "input_resolution": {
                    "width": self.settings.model.input_width,
                    "height": self.settings.model.input_height,
                },
                "precision": self.precision,
                "message": "CNN model training is currently active.",
            }

        exists = self.validate_checkpoint_path()
        if self._loaded and self._model is not None:
            status = "TRAINED"
            trained = True
            msg = f"Trained CNN model loaded on {self.device} ({self.precision.upper()})."
        elif self._load_error is not None and exists:
            status = "MODEL_LOAD_ERROR"
            trained = False
            msg = f"MODEL_NOT_READY: Checkpoint exists at {self.checkpoint_path}, but failed to load: {self._load_error}"
        elif exists:
            status = "AVAILABLE_NOT_LOADED"
            trained = True
            msg = f"Trained checkpoint found at {self.checkpoint_path}, pending load (MODEL_NOT_READY)."
        else:
            status = "NOT_TRAINED"
            trained = False
            msg = "MODEL_NOT_READY: CNN model is NOT_TRAINED. No valid checkpoint found."

        return {
            "model_status": status,
            "trained": trained,
            "loaded": self._loaded,
            "checkpoint_path": str(self.checkpoint_path),
            "checkpoint_exists": exists,
            "device": self.device,
            "input_resolution": {
                "width": self.settings.model.input_width,
                "height": self.settings.model.input_height,
            },
            "precision": self.precision,
            "message": msg,
        }

    def get_phase6_status(self) -> Dict[str, Any]:
        """Return extended Phase 6 readiness, indicator, parameter, and GPU error state."""
        base = self.get_status()
        if self._last_gpu_error is not None:
            indicator = "GPU ERROR"
        elif not base["loaded"]:
            indicator = "MODEL NOT READY"
        elif not self._enhancement_enabled:
            indicator = "ENHANCEMENT DISABLED"
        else:
            indicator = "MODEL READY"

        return {
            **base,
            "status_indicator": indicator,
            "model_name": self._checkpoint_meta.get("model_name", self.settings.model.name),
            "checkpoint_loaded_once": self._load_count == 1 and self._loaded,
            "load_count": self._load_count,
            "epoch": self._checkpoint_meta.get("epoch"),
            "total_parameters": self._param_summary.get("total_parameters"),
            "parameter_size_mb": self._param_summary.get("parameter_size_mb"),
            "enhancement_enabled": self._enhancement_enabled,
            "last_gpu_error": self._last_gpu_error,
        }
