from __future__ import annotations

import threading
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.ml.gradcam import generate_gradcam_overlay_base64
from app.ml.inject_shield import InjectShieldNet, detect_pattern_hits, normalize_for_shield
from app.ml.multimodal_net import (
    GatedMultimodalDocNet,
    encode_layout_tokens,
    preprocess_image_tensor,
    shannon_entropy,
)
from app.schemas import (
    DOC_CLASS_LABELS,
    DOC_CLASSES,
    BBoxItem,
    FusionPrediction,
    InjectionAssessment,
    StealthFinding,
)


@dataclass
class LoadedModels:
    fusion_model: GatedMultimodalDocNet
    shield_model: InjectShieldNet
    shield_vectorizer: object | None
    temperature: float


@lru_cache(maxsize=1)
def get_loaded_models() -> LoadedModels:
    fusion_path = settings.models_dir / "verifuse_multimodal.pt"
    shield_path = settings.models_dir / "inject_shield.pt"

    fusion = GatedMultimodalDocNet(num_classes=len(DOC_CLASSES))
    temp = 1.0
    if fusion_path.exists():
        ckpt = torch.load(fusion_path, map_location="cpu", weights_only=False)
        fusion.load_state_dict(ckpt["state_dict"])
        temp = float(ckpt.get("temperature", float(fusion.temperature.item())))
        fusion.temperature.fill_(temp)
    fusion.eval()

    shield_vectorizer = None
    if shield_path.exists():
        s_ckpt = torch.load(shield_path, map_location="cpu", weights_only=False)
        shield = InjectShieldNet(input_dim=int(s_ckpt["input_dim"]))
        shield.load_state_dict(s_ckpt["state_dict"])
        shield_vectorizer = s_ckpt["vectorizer"]
    else:
        shield = InjectShieldNet()
    shield.eval()

    return LoadedModels(
        fusion_model=fusion,
        shield_model=shield,
        shield_vectorizer=shield_vectorizer,
        temperature=temp,
    )


def reset_model_cache() -> None:
    get_loaded_models.cache_clear()


@torch.no_grad()
def assess_injection(
    full_text: str,
    bboxes: list[BBoxItem],
    stealth_findings: list[StealthFinding],
) -> InjectionAssessment:
    models = get_loaded_models()
    shield = models.shield_model

    # Score multi-word sentences (>=5 words) + stealth lines + full document (using de-obfuscated text!)
    raw_candidates = [b.text for b in bboxes if len(b.text.split()) >= 5]
    if full_text.strip():
        raw_candidates.append(full_text[:700])
    for sf in stealth_findings:
        if sf.text.strip():
            raw_candidates.append(sf.text)
    candidate_lines = [normalize_for_shield(line) for line in raw_candidates if line.strip()]

    neural_score = 0.0
    if candidate_lines and models.shield_vectorizer is not None:
        feats = models.shield_vectorizer.transform(candidate_lines).toarray().astype(np.float32)
        probs = torch.sigmoid(shield(torch.from_numpy(feats))).cpu().numpy()
        neural_score = float(np.max(probs))

    patterns = detect_pattern_hits(full_text)
    stealth_score = 0.0
    if stealth_findings:
        stealth_score = 0.94 if (patterns or neural_score >= 0.45) else 0.72

    pattern_boost = 0.90 if patterns else 0.0
    if stealth_findings or patterns:
        risk_score = min(1.0, max(stealth_score, 0.50 * neural_score + 0.50 * pattern_boost))
        blocked = bool(risk_score >= settings.injection_block_threshold)
    else:
        risk_score = min(1.0, neural_score * 0.85)
        blocked = bool(neural_score >= 0.82)

    sanitized_lines = [b.text for b in bboxes if not b.is_stealth and not detect_pattern_hits(b.text)]
    return InjectionAssessment(
        blocked=blocked,
        risk_score=round(risk_score, 4),
        neural_score=round(neural_score, 4),
        stealth_score=round(stealth_score, 4),
        detected_patterns=patterns,
        stealth_findings=stealth_findings,
        sanitized_text_preview="\n".join(sanitized_lines[:8]),
    )


_XAI_LOCK = threading.Lock()


def classify_document_with_xai(
    image: Image.Image,
    bboxes: list[BBoxItem],
) -> tuple[FusionPrediction, str]:
    """Run GatedMultimodalDocNet + Temperature Calibration + OOD check + real Grad-CAM."""
    models = get_loaded_models()
    model = models.fusion_model
    temp = max(0.25, models.temperature)

    img_t = preprocess_image_tensor(image)
    t_ids, coords, ocr_qual = encode_layout_tokens(bboxes)

    with torch.no_grad():
        out = model(
            img_t.unsqueeze(0),
            t_ids.unsqueeze(0),
            coords.unsqueeze(0),
            ocr_qual.unsqueeze(0),
            modality_mode="fusion",
        )
        raw_probs = torch.softmax(out.fused_logits[0], dim=-1).cpu().numpy()
        cal_probs = torch.softmax(out.fused_logits[0] / temp, dim=-1).cpu().numpy()
        vis_probs = torch.softmax(out.vision_logits[0] / temp, dim=-1).cpu().numpy()
        txt_probs = torch.softmax(out.text_logits[0] / temp, dim=-1).cpu().numpy()
        w_v = float(out.vision_weight[0].item())
        w_t = float(out.text_weight[0].item())
        protos = model.class_prototypes.cpu()
        max_proto_sim = float((out.joint_embedding[0].cpu() @ protos.T).max().item()) if protos.abs().sum() > 0 else 1.0
        sim_thresh = float(model.ood_sim_threshold.item())

    top_idx = int(np.argmax(cal_probs))
    cal_conf = float(cal_probs[top_idx])
    raw_conf = float(raw_probs[top_idx])
    ent = shannon_entropy(cal_probs)

    # Check calibrated confidence/entropy + neural prototype cosine similarity + domain vocabulary
    domain_keywords = {
        "rechnung", "handelsrechnung", "teilrechnung", "belegdatum", "kundennummer", "kunden-nr",
        "rechnungsbetrag", "endbetrag", "steuernummer", "zugferd", "factur-x", "ust", "mwst",
        "iban", "netto", "brutto", "cmr", "frachtbrief", "incoterms", "lieferschein", "artikel",
        "wareneingang", "compliance", "dora", "iso", "zertifikat", "vertrag", "auftragnehmer",
        "auftraggeber", "dsgvo", "paletten",
    }
    visible_lower = " ".join(b.text.lower() for b in bboxes if not b.is_stealth)
    domain_hits = sum(1 for kw in domain_keywords if kw in visible_lower)

    is_ood = False
    ood_reason = None
    if cal_conf < settings.ood_confidence_threshold or ent > settings.ood_entropy_threshold:
        # Allow strong real-world business docs (e.g. unseen ZUGFeRD templates) if text stream is confident
        if not (domain_hits >= 4 and cal_conf >= 0.44 and ent <= 1.32):
            is_ood = True
            ood_reason = f"Kalibrierte Konfidenz ({cal_conf:.2f}) / Entropie ({ent:.2f}) außerhalb der Vertrauensgrenze."
    elif max_proto_sim < (sim_thresh - 0.08) and cal_conf < 0.85 and domain_hits < 3:
        is_ood = True
        ood_reason = f"Embedding-Distanz zu allen 5 Dokument-Prototypen zu groß (Cosine-Sim {max_proto_sim:.2f} < {sim_thresh:.2f})."
    elif domain_hits == 0 and len(visible_lower) > 60:
        is_ood = True
        ood_reason = "Keine bekannten Geschäfts-/Compliance-Domänenmerkmale erkannt (semantischer OOD-Guard)."

    pred_class = "ood_unknown" if is_ood else DOC_CLASSES[top_idx]
    pred_label = DOC_CLASS_LABELS[pred_class]

    # Real PyTorch Grad-CAM overlay aligned to page image (lock protects shared model hooks across FastAPI worker threads)
    with _XAI_LOCK:
        gradcam_b64 = generate_gradcam_overlay_base64(
            model=model,
            img_tensor=img_t,
            token_ids=t_ids,
            coords=coords,
            ocr_quality=ocr_qual,
            target_class=top_idx,
            orig_size=image.size,
        )

    prediction = FusionPrediction(
        predicted_class=pred_class,
        predicted_label=pred_label,
        calibrated_confidence=round(cal_conf, 4),
        raw_confidence=round(raw_conf, 4),
        entropy=round(ent, 4),
        is_ood=is_ood,
        ood_reason=ood_reason,
        vision_weight=round(w_v, 3),
        text_weight=round(w_t, 3),
        class_probabilities={c: round(float(cal_probs[i]), 4) for i, c in enumerate(DOC_CLASSES)},
        vision_probabilities={c: round(float(vis_probs[i]), 4) for i, c in enumerate(DOC_CLASSES)},
        text_probabilities={c: round(float(txt_probs[i]), 4) for i, c in enumerate(DOC_CLASSES)},
        temperature=round(temp, 3),
    )
    return prediction, gradcam_b64
