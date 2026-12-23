"""Weight initialization, checkpoint serialization/validation, and parameter utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from utils.logger import get_app_logger

if TYPE_CHECKING:
    from models.cnn_model import SmokeNetLite
    from models.model_config import SmokeNetConfig

logger = get_app_logger()

REQUIRED_CHECKPOINT_KEYS = (
    "model_state_dict",
    "model_config",
    "architecture_version",
    "framework_version",
    "checkpoint_metadata",
)


def initialize_weights(model: nn.Module) -> None:
    """Apply Kaiming initialization to Conv2d layers and near-identity init on output head."""
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.GroupNorm):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    # Keep initial residual prediction small so untrained forward pass preserves scene structure
    output_head = getattr(model, "output_head", None)
    if isinstance(output_head, nn.Sequential) and len(output_head) > 0:
        last_layer = output_head[-1]
        if isinstance(last_layer, nn.Conv2d):
            nn.init.normal_(last_layer.weight, mean=0.0, std=1e-3)
            if last_layer.bias is not None:
                nn.init.zeros_(last_layer.bias)


def count_model_parameters(model: nn.Module) -> Tuple[int, int, float]:
    """Return (total_params, trainable_params, parameter_size_mb)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    byte_size = sum(p.numel() * p.element_size() for p in model.parameters())
    return total, trainable, round(byte_size / (1024 ** 2), 4)


def build_checkpoint_payload(
    model: "SmokeNetLite",
    trained: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct a structured state_dict-based checkpoint dictionary."""
    meta: Dict[str, Any] = {
        "trained": bool(trained),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "note": "Trained checkpoint" if trained else "Untrained architecture serialization test only",
    }
    if metadata:
        meta.update(metadata)

    return {
        "model_state_dict": model.state_dict(),
        "model_config": model.config.to_dict(),
        "architecture_version": model.ARCHITECTURE_VERSION,
        "framework_version": str(torch.__version__),
        "checkpoint_metadata": meta,
    }


def save_model_checkpoint(
    model: "SmokeNetLite",
    checkpoint_path: str | Path,
    trained: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a validated state_dict checkpoint to disk."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_checkpoint_payload(model, trained=trained, metadata=metadata)
    torch.save(payload, path)
    logger.info("Saved model checkpoint to %s (trained=%s).", path, trained)
    return path


def validate_checkpoint_payload(
    payload: Any,
    expected_config: Optional["SmokeNetConfig"] = None,
) -> Dict[str, Any]:
    """Verify checkpoint structure, RGB channel compatibility, and architecture match."""
    if not isinstance(payload, dict):
        raise ValueError("Invalid checkpoint format: expected a dictionary payload.")

    missing = [k for k in REQUIRED_CHECKPOINT_KEYS if k not in payload]
    if missing:
        raise ValueError(f"Incompatible checkpoint; missing required keys: {missing}")

    cfg_dict = payload["model_config"]
    if not isinstance(cfg_dict, dict):
        raise ValueError("Invalid checkpoint: 'model_config' must be a dict.")

    in_ch = cfg_dict.get("input_channels")
    out_ch = cfg_dict.get("output_channels")
    if in_ch != 3 or out_ch != 3:
        raise ValueError(
            f"Incompatible checkpoint channels: expected input=3, output=3, got {in_ch}, {out_ch}."
        )

    if expected_config is not None:
        for key in ("encoder_channels", "residual_blocks", "attention_enabled", "use_depthwise_separable", "lightweight_mode"):
            if cfg_dict.get(key) != getattr(expected_config, key):
                raise ValueError(
                    f"Checkpoint mismatch for '{key}': expected {getattr(expected_config, key)}, got {cfg_dict.get(key)}"
                )
    return payload


def load_model_checkpoint(
    checkpoint_path: str | Path,
    device: str = "cpu",
    expected_config: Optional["SmokeNetConfig"] = None,
) -> Tuple["SmokeNetLite", Dict[str, Any]]:
    """Load and validate a SmokeNetLite state_dict checkpoint onto CUDA or CPU."""
    from models.cnn_model import SmokeNetLite
    from models.model_config import SmokeNetConfig

    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {path}")

    payload = torch.load(path, map_location=device, weights_only=True)
    validate_checkpoint_payload(payload, expected_config=expected_config)

    cfg = SmokeNetConfig(**payload["model_config"])
    model = SmokeNetLite(config=cfg)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    logger.info("Loaded SmokeNetLite checkpoint from %s onto %s.", path, device)
    return model, payload["checkpoint_metadata"]
