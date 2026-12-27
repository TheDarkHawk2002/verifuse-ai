from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from app.schemas import DOC_CLASSES, BBoxItem

IMG_WIDTH = 160
IMG_HEIGHT = 224
MAX_TOKENS = 96
VOCAB_SIZE = 2048
TOKEN_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9§€%]+")


def hash_token(token: str, vocab_size: int = VOCAB_SIZE) -> int:
    """Deterministic cross-platform token hash (index 0 reserved for PAD)."""
    digest = hashlib.blake2b(token.lower().encode("utf-8"), digest_size=4).digest()
    val = int.from_bytes(digest, "little")
    return 1 + (val % (vocab_size - 1))


def preprocess_image_tensor(img: Image.Image) -> torch.Tensor:
    """Convert PIL RGB image into normalized [3, H, W] float32 tensor."""
    resized = img.convert("RGB").resize((IMG_WIDTH, IMG_HEIGHT), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    # Normalize around document-paper mean/std
    arr = (arr - 0.85) / 0.25
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def encode_layout_tokens(
    bboxes: list[BBoxItem],
    max_tokens: int = MAX_TOKENS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode OCR/PDF text + 2D bounding boxes into fixed-length tensors + quality vector."""
    token_ids = np.zeros((max_tokens,), dtype=np.int64)
    coords = np.zeros((max_tokens, 6), dtype=np.float32)

    visible_boxes = [b for b in bboxes if not b.is_stealth]
    idx = 0
    confs: list[float] = []
    garbled_count = 0
    total_words = 0

    for bb in visible_boxes:
        w = max(0.0, bb.x1 - bb.x0)
        h = max(0.0, bb.y1 - bb.y0)
        words = TOKEN_RE.findall(bb.text)
        confs.append(bb.confidence)
        for word in words:
            total_words += 1
            if any(ch in word for ch in ("#", "?", "*")):
                garbled_count += 1
            if idx >= max_tokens:
                break
            token_ids[idx] = hash_token(word)
            coords[idx] = [bb.x0, bb.y0, bb.x1, bb.y1, w, h]
            idx += 1
            # Add character 4-gram for morphologically rich German compound words (e.g. Frachtbrief, Umsatzsteuer)
            lw = word.lower()
            if len(lw) >= 6 and idx < max_tokens:
                token_ids[idx] = hash_token("g4:" + lw[:4])
                coords[idx] = [bb.x0, bb.y0, bb.x1, bb.y1, w, h]
                idx += 1
        if idx >= max_tokens:
            break

    fill_ratio = min(1.0, idx / float(max_tokens))
    mean_conf = float(np.mean(confs)) if confs else 0.0
    garble_ratio = garbled_count / float(max(1, total_words))
    ocr_quality = np.array([fill_ratio, mean_conf, garble_ratio], dtype=np.float32)

    return (
        torch.from_numpy(token_ids),
        torch.from_numpy(coords),
        torch.from_numpy(ocr_quality),
    )


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.net(x) + self.shortcut(x))


class VisionStream(nn.Module):
    """Lightweight 4-stage Residual CNN with spatial feature map exposed for Grad-CAM."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.stage1 = ConvBlock(24, 32, stride=2)
        self.stage2 = ConvBlock(32, 64, stride=2)
        self.stage3 = ConvBlock(64, 96, stride=2)
        self.last_conv = ConvBlock(96, embed_dim, stride=1)  # 14x10 feature map for crisp Grad-CAM!
        self.dropout = nn.Dropout(0.20)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        return self.last_conv(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.forward_features(x)
        pooled = fmap.mean(dim=(2, 3))
        return self.dropout(pooled)


class LayoutTextStream(nn.Module):
    """LayoutLM-inspired 2D-BBox + Token Multi-Scale 1D-CNN with Attention Pooling."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, embed_dim: int = 128) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.bbox_proj = nn.Sequential(
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, 64),
        )
        self.conv_k1 = nn.Conv1d(128, 64, kernel_size=1)
        self.conv_k3 = nn.Conv1d(128, 64, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(embed_dim)
        self.attn_score = nn.Linear(embed_dim, 1)
        self.dropout = nn.Dropout(0.20)

    def forward(self, token_ids: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        mask = (token_ids != 0).float()  # [B, L]
        t_emb = self.token_emb(token_ids)
        b_emb = self.bbox_proj(coords)
        h = torch.cat([t_emb, b_emb], dim=-1)  # [B, L, 128]
        h_t = h.transpose(1, 2)  # [B, 128, L]
        c1 = F.gelu(self.conv_k1(h_t))
        c3 = F.gelu(self.conv_k3(h_t))
        feat = torch.cat([c1, c3], dim=1).transpose(1, 2)  # [B, L, 128]
        feat = self.norm(feat)

        scores = self.attn_score(feat).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e4)
        weights = torch.softmax(scores, dim=-1)
        # If sequence is completely empty (blank OCR), return zeros cleanly
        has_tokens = (mask.sum(dim=-1, keepdim=True) > 0).float()
        pooled = torch.sum(feat * weights.unsqueeze(-1), dim=1) * has_tokens
        return self.dropout(pooled)


@dataclass
class FusionOutputs:
    fused_logits: torch.Tensor
    vision_logits: torch.Tensor
    text_logits: torch.Tensor
    vision_weight: torch.Tensor
    text_weight: torch.Tensor
    joint_embedding: torch.Tensor


class GatedMultimodalDocNet(nn.Module):
    """Confidence-Gated Vision + Layout/Text Logit-Fusion Network with Temperature Scaling & OOD Prototypes."""

    def __init__(self, num_classes: int = len(DOC_CLASSES), embed_dim: int = 128) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.vision = VisionStream(embed_dim=embed_dim)
        self.layout_text = LayoutTextStream(vocab_size=VOCAB_SIZE, embed_dim=embed_dim)

        self.vision_head = nn.Linear(embed_dim, num_classes)
        self.text_head = nn.Linear(embed_dim, num_classes)
        self.cross_head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(embed_dim, num_classes),
        )
        # Gate learns per-document modality reliability from both embeddings + OCR quality stats
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * 2 + 3, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        # Post-hoc temperature scaling scalar (optimized on validation set, clamped >= 1.0)
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))
        # Normalized class centroids in joint embedding space for neural OOD detection
        self.register_buffer("class_prototypes", torch.zeros((num_classes, embed_dim * 2), dtype=torch.float32))
        self.register_buffer("ood_sim_threshold", torch.tensor(0.55, dtype=torch.float32))

    def forward(
        self,
        image: torch.Tensor,
        token_ids: torch.Tensor,
        coords: torch.Tensor,
        ocr_quality: torch.Tensor,
        modality_mode: str = "fusion",
    ) -> FusionOutputs:
        h_v = self.vision(image)
        h_t = self.layout_text(token_ids, coords)
        joint = F.normalize(torch.cat([h_v, h_t], dim=-1), dim=-1)

        # Modality dropout during fusion training so neither stream dominates lazily
        if self.training and modality_mode == "fusion":
            p = torch.rand(image.size(0), 1, device=image.device)
            drop_t = (p < 0.22).float()
            drop_v = ((p >= 0.22) & (p < 0.42)).float()
            h_t = h_t * (1.0 - drop_t)
            h_v = h_v * (1.0 - drop_v)

        logits_v = self.vision_head(h_v)
        logits_t = self.text_head(h_t)

        if modality_mode == "vision_only":
            ones = torch.ones((image.size(0),), device=image.device)
            zeros = torch.zeros((image.size(0),), device=image.device)
            return FusionOutputs(logits_v, logits_v, logits_t, ones, zeros, joint)
        if modality_mode == "text_only":
            ones = torch.ones((image.size(0),), device=image.device)
            zeros = torch.zeros((image.size(0),), device=image.device)
            return FusionOutputs(logits_t, logits_v, logits_t, zeros, ones, joint)

        gate_in = torch.cat([h_v, h_t, ocr_quality], dim=-1)
        gate_w = torch.softmax(self.gate_net(gate_in), dim=-1)  # [B, 2]
        w_v = gate_w[:, 0]
        w_t = gate_w[:, 1]

        logits_cross = self.cross_head(torch.cat([h_v, h_t], dim=-1))
        fused = w_v.unsqueeze(-1) * logits_v + w_t.unsqueeze(-1) * logits_t + 0.35 * logits_cross
        return FusionOutputs(fused, logits_v, logits_t, w_v, w_t, joint)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) — lower is better."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return round(ece, 4)


def fit_temperature(val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
    """Find scalar temperature T >= 1.0 minimizing validation NLL (prevents over-sharpening)."""
    best_t = 1.0
    best_nll = float("inf")
    logits_cpu = val_logits.detach().cpu().float()
    labels_cpu = val_labels.detach().cpu().long()
    for t in np.linspace(1.0, 3.8, 57):
        nll = float(F.cross_entropy(logits_cpu / float(t), labels_cpu).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 3)


def shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-8, 1.0)
    return float(-np.sum(p * np.log(p)))


def max_entropy(num_classes: int = len(DOC_CLASSES)) -> float:
    return math.log(num_classes)
