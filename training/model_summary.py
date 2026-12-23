"""Generate SmokeNet-Lite model summary, parameter JSON, and architecture diagram."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image, ImageDraw

from models.cnn_model import SmokeNetLite
from models.model_config import SmokeNetConfig, load_model_config
from utils.gpu_utils import get_gpu_info
from utils.model_utils import count_model_parameters


def _measure_stage_activations(model: SmokeNetLite, input_shape: tuple[int, int, int, int]) -> Dict[str, Any]:
    """Run a single CPU forward pass with hooks to measure genuine stage shapes and activations."""
    stage_records: List[Dict[str, Any]] = []
    total_activation_bytes = 0

    def _record_tensor(stage_name: str, tensor_or_tuple: Any, mod: torch.nn.Module) -> None:
        nonlocal total_activation_bytes
        tensors = tensor_or_tuple if isinstance(tensor_or_tuple, tuple) else (tensor_or_tuple,)
        shapes = [list(t.shape) for t in tensors if isinstance(t, torch.Tensor)]
        act_bytes = sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))
        total_activation_bytes += act_bytes
        mod_params = sum(p.numel() for p in mod.parameters())
        stage_records.append(
            {
                "stage": stage_name,
                "output_shapes": shapes,
                "parameters": mod_params,
                "activation_mb": round(act_bytes / (1024 ** 2), 4),
            }
        )

    hooks = []
    hooks.append(model.stem.register_forward_hook(lambda m, _i, o: _record_tensor("Stem", o, m)))
    for idx, enc in enumerate(model.encoders, start=1):
        hooks.append(enc.register_forward_hook(lambda m, _i, o, s=idx: _record_tensor(f"Encoder Stage {s}", o, m)))
    hooks.append(model.bottleneck.register_forward_hook(lambda m, _i, o: _record_tensor("Bottleneck", o, m)))
    for idx, dec in enumerate(model.decoders, start=1):
        hooks.append(dec.register_forward_hook(lambda m, _i, o, s=idx: _record_tensor(f"Decoder Stage {s}", o, m)))
    hooks.append(model.output_head.register_forward_hook(lambda m, _i, o: _record_tensor("Residual Output Head", o, m)))

    model_cpu = model.to("cpu").eval()
    x = torch.zeros(input_shape, dtype=torch.float32, device="cpu")
    try:
        with torch.inference_mode():
            out = model_cpu(x)
    finally:
        for h in hooks:
            h.remove()

    return {
        "input_shape": list(input_shape),
        "output_shape": list(out.shape),
        "stages": stage_records,
        "estimated_stage_activation_mb": round(total_activation_bytes / (1024 ** 2), 4),
    }


def _draw_architecture_diagram(summary_data: Dict[str, Any], out_png: Path) -> None:
    """Render a crisp vertical architecture diagram matching the required SmokeNet-Lite flow."""
    stages_by_name = {s["stage"]: s for s in summary_data["stages"]}
    ch = summary_data["model_config"]["encoder_channels"]
    b, c, h, w = summary_data["input_shape"]

    nodes = [
        ("Input RGB", f"Shape: ({b}, {c}, {h}, {w}) | Range: [0, 1] | UNTRAINED"),
        ("Encoder Stage 1", f"Conv + ResBlock(DW) + Attn -> Skip ({ch[0]} ch) & Down /2 | {stages_by_name['Encoder Stage 1']['parameters']:,} params"),
        ("Encoder Stage 2", f"ResBlock(DW) + Attn -> Skip ({ch[1]} ch) & Down /2 | {stages_by_name['Encoder Stage 2']['parameters']:,} params"),
        ("Encoder Stage 3", f"ResBlock(DW) + Attn -> Skip ({ch[2]} ch) & Down /2 | {stages_by_name['Encoder Stage 3']['parameters']:,} params"),
        ("Encoder Stage 4", f"ResBlock(DW) + Attn -> Skip ({ch[3]} ch) & Down /2 | {stages_by_name['Encoder Stage 4']['parameters']:,} params"),
        ("Bottleneck", f"{summary_data['model_config']['residual_blocks']}x ResidualBlock(DW) + ChannelAttention ({ch[-1]} ch) | {stages_by_name['Bottleneck']['parameters']:,} params"),
        ("Decoder with Skip Connections", f"4 Stages: Bilinear Upsample + Concat Skip + ResBlock | {sum(stages_by_name[f'Decoder Stage {i}']['parameters'] for i in range(1, len(ch) + 1)):,} params"),
        ("Residual Output", f"ConvHead -> predicted_residual + clamp(Input + residual, 0, 1) | {stages_by_name['Residual Output Head']['parameters']:,} params"),
        ("Enhanced RGB", f"Shape: ({b}, {c}, {h}, {w}) | Preserved Spatial Dimensions"),
    ]

    width, height = 940, 1020
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Header
    draw.rectangle([0, 0, width, 68], fill=(235, 245, 255))
    draw.line([0, 68, width, 68], fill=(125, 211, 252), width=2)
    draw.text(
        (28, 16),
        f"{summary_data['model_name']} Architecture Diagram (MODEL STATUS: UNTRAINED)",
        fill=(12, 74, 110),
    )
    draw.text(
        (28, 38),
        f"Total Params: {summary_data['total_parameters']:,} ({summary_data['parameter_size_mb']:.3f} MB) | "
        f"Stage Activation Est: {summary_data['estimated_stage_activation_mb']:.2f} MB | Device: {summary_data['device']['device_name'] or 'CPU'}",
        fill=(51, 65, 85),
    )

    box_x = 120
    box_w = 560
    box_h = 66
    gap = 34
    y = 92

    for idx, (title, subtitle) in enumerate(nodes):
        is_io = idx in (0, len(nodes) - 1)
        is_bottleneck = title == "Bottleneck"
        fill_col = (224, 242, 254) if is_io else ((240, 249, 255) if is_bottleneck else (248, 251, 255))
        border_col = (2, 132, 199) if (is_io or is_bottleneck) else (147, 197, 253)

        draw.rounded_rectangle([box_x, y, box_x + box_w, y + box_h], radius=10, fill=fill_col, outline=border_col, width=2)
        draw.text((box_x + 18, y + 12), title, fill=(12, 74, 110))
        draw.text((box_x + 18, y + 36), subtitle, fill=(30, 41, 59))

        if idx < len(nodes) - 1:
            cx = box_x + box_w // 2
            y1 = y + box_h
            y2 = y + box_h + gap
            draw.line([cx, y1, cx, y2 - 4], fill=(2, 132, 199), width=3)
            draw.polygon([(cx - 6, y2 - 9), (cx + 6, y2 - 9), (cx, y2)], fill=(2, 132, 199))
        y += box_h + gap

    # Side skip-connection bracket from Encoder stages to Decoder
    enc_mid_y = 92 + (box_h + gap) * 2 + box_h // 2
    dec_y = 92 + (box_h + gap) * 6 + box_h // 2
    skip_x = box_x + box_w + 55
    draw.line([box_x + box_w, enc_mid_y, skip_x, enc_mid_y], fill=(14, 165, 233), width=2)
    draw.line([skip_x, enc_mid_y, skip_x, dec_y], fill=(14, 165, 233), width=2)
    draw.line([skip_x, dec_y, box_x + box_w + 4, dec_y], fill=(14, 165, 233), width=2)
    draw.polygon(
        [(box_x + box_w + 10, dec_y - 5), (box_x + box_w + 10, dec_y + 5), (box_x + box_w, dec_y)],
        fill=(14, 165, 233),
    )
    draw.text((skip_x + 10, (enc_mid_y + dec_y) // 2 - 12), "Multi-Scale", fill=(3, 105, 161))
    draw.text((skip_x + 10, (enc_mid_y + dec_y) // 2 + 6), "Skip Connections", fill=(3, 105, 161))

    # Residual input-to-output skip on left
    in_y = 92 + box_h // 2
    res_y = 92 + (box_h + gap) * 7 + box_h // 2
    left_x = 55
    draw.line([box_x, in_y, left_x, in_y], fill=(56, 189, 248), width=2)
    draw.line([left_x, in_y, left_x, res_y], fill=(56, 189, 248), width=2)
    draw.line([left_x, res_y, box_x - 4, res_y], fill=(56, 189, 248), width=2)
    draw.polygon([(box_x - 10, res_y - 5), (box_x - 10, res_y + 5), (box_x, res_y)], fill=(56, 189, 248))
    draw.text((12, (in_y + res_y) // 2 - 8), "Global", fill=(3, 105, 161))
    draw.text((12, (in_y + res_y) // 2 + 10), "Residual", fill=(3, 105, 161))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png, format="PNG")


def generate_model_summary(
    config: Optional[SmokeNetConfig] = None,
    workspace_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate text summary, parameter JSON, and architecture diagram PNG."""
    root = (workspace_root or Path(__file__).resolve().parent.parent).resolve()
    cfg = config or load_model_config()
    model = SmokeNetLite(config=cfg)
    total_params, trainable_params, size_mb = count_model_parameters(model)

    input_shape = (1, cfg.input_channels, cfg.input_height, cfg.input_width)
    act_info = _measure_stage_activations(model, input_shape)
    gpu = get_gpu_info(preferred_device=cfg.device_mode, enable_gpu=(cfg.device_mode != "cpu"))

    summary_data: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": cfg.name,
        "model_status": "UNTRAINED",
        "architecture_version": model.ARCHITECTURE_VERSION,
        "model_config": cfg.to_dict(),
        "input_shape": act_info["input_shape"],
        "output_shape": act_info["output_shape"],
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": total_params - trainable_params,
        "parameter_size_mb": size_mb,
        "estimated_stage_activation_mb": act_info["estimated_stage_activation_mb"],
        "stages": act_info["stages"],
        "device": gpu.to_dict(),
    }

    arch_dir = root / "outputs" / "architecture"
    arch_dir.mkdir(parents=True, exist_ok=True)

    json_path = arch_dir / "model_parameters.json"
    json_path.write_text(json.dumps(summary_data, indent=2), encoding="utf-8")

    lines = [
        "=" * 74,
        f"Model Name            : {cfg.name} (v{model.ARCHITECTURE_VERSION})",
        "Model Status          : UNTRAINED (Phase 3 Architecture Verification)",
        f"Input Shape           : {tuple(act_info['input_shape'])}",
        f"Output Shape          : {tuple(act_info['output_shape'])}",
        f"Total Parameters      : {total_params:,}",
        f"Trainable Parameters  : {trainable_params:,}",
        f"Parameter Size        : {size_mb:.4f} MB (FP32)",
        f"Stage Activation Est. : {act_info['estimated_stage_activation_mb']:.4f} MB (batch=1, 256x256)",
        f"Target Hardware       : {gpu.device_name or 'CPU'} (CUDA Available: {gpu.cuda_available})",
        f"Encoder Channels      : {cfg.effective_channels()}",
        f"Residual Blocks (BN)  : {cfg.residual_blocks}",
        f"Attention Enabled     : {cfg.attention_enabled}",
        f"Depthwise Separable   : {cfg.use_depthwise_separable}",
        f"Residual Output       : {cfg.residual_output}",
        "-" * 74,
        "Stage Breakdown:",
    ]
    for st in act_info["stages"]:
        lines.append(
            f"  - {st['stage']:<22} | params={st['parameters']:>8,} | act={st['activation_mb']:>6.4f} MB | out={st['output_shapes']}"
        )
    lines.append("=" * 74)
    lines.append("")
    lines.append(str(model))

    txt_path = arch_dir / "model_summary.txt"
    txt_path.write_text("\n".join(lines), encoding="utf-8")

    png_path = arch_dir / "model_architecture.png"
    _draw_architecture_diagram(summary_data, png_path)

    return summary_data


if __name__ == "__main__":
    data = generate_model_summary()
    print(f"Model: {data['model_name']} | Params: {data['total_parameters']:,} ({data['parameter_size_mb']:.4f} MB)")
    print(f"Activation Est (batch=1): {data['estimated_stage_activation_mb']:.4f} MB")
    print(f"Input: {data['input_shape']} -> Output: {data['output_shape']}")
