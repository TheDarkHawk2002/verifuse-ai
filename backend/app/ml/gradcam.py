from __future__ import annotations

import base64
import io

import numpy as np
import torch
from PIL import Image

from app.ml.multimodal_net import GatedMultimodalDocNet


def _colormap_turbo_like(heat: np.ndarray) -> np.ndarray:
    """Map [0,1] scalar heatmap into crisp RGBA overlay (cyan -> amber -> red, transparent when low)."""
    h = np.clip(heat, 0.0, 1.0)
    r = np.clip(2.0 * h - 0.35, 0.0, 1.0)
    g = np.clip(1.6 * (1.0 - np.abs(h - 0.55) * 1.6), 0.0, 1.0)
    b = np.clip(1.3 - 2.1 * h, 0.0, 1.0)
    # Keep background clean & transparent where attention is low
    alpha = np.where(h < 0.22, 0.0, np.clip((h - 0.18) * 0.85, 0.0, 0.72))
    rgba = np.stack([r * 255, g * 255, b * 255, alpha * 255], axis=-1).astype(np.uint8)
    return rgba


def generate_gradcam_overlay_base64(
    model: GatedMultimodalDocNet,
    img_tensor: torch.Tensor,
    token_ids: torch.Tensor,
    coords: torch.Tensor,
    ocr_quality: torch.Tensor,
    target_class: int,
    orig_size: tuple[int, int],
) -> str:
    """Compute real PyTorch Grad-CAM on vision.last_conv and return RGBA PNG base64 aligned to orig_size."""
    model.eval()
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module, _inp, output):
        activations.append(output)

    def bwd_hook(_module, _grad_in, grad_out):
        gradients.append(grad_out[0])

    h_fwd = model.vision.last_conv.register_forward_hook(fwd_hook)
    h_bwd = model.vision.last_conv.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        x_img = img_tensor.unsqueeze(0).clone().detach().requires_grad_(True)
        out = model(
            x_img,
            token_ids.unsqueeze(0),
            coords.unsqueeze(0),
            ocr_quality.unsqueeze(0),
            modality_mode="fusion",
        )
        # Backprop from fused logit + vision logit so heatmap reflects vision evidence even when text is strong
        score = out.fused_logits[0, target_class] + 0.5 * out.vision_logits[0, target_class]
        score.backward()

        act = activations[0].detach().cpu()[0]  # [C, H, W]
        grad = gradients[0].detach().cpu()[0]  # [C, H, W]
        weights = grad.mean(dim=(1, 2))  # [C]
        cam = torch.relu((weights[:, None, None] * act).sum(dim=0)).numpy()
        if cam.max() > 1e-6:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        else:
            cam = np.zeros_like(cam)
    finally:
        h_fwd.remove()
        h_bwd.remove()
        model.zero_grad(set_to_none=True)

    # Upsample smoothly to original document size
    cam_u8 = (cam * 255).astype(np.uint8)
    cam_resized = np.asarray(Image.fromarray(cam_u8).resize(orig_size, Image.BICUBIC), dtype=np.float32) / 255.0
    rgba = _colormap_turbo_like(cam_resized)
    overlay = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    overlay.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")
