from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from app.config import settings
from app.data.doc_generator import create_showcase_demos, generate_document
from app.data.ocr_extractor import extract_from_pdf_bytes, simulate_noisy_ocr_bboxes
from app.ml.device import get_best_device
from app.ml.inject_shield import InjectShieldNet, build_shield_dataset, build_shield_vectorizer
from app.ml.multimodal_net import (
    GatedMultimodalDocNet,
    compute_ece,
    encode_layout_tokens,
    fit_temperature,
    preprocess_image_tensor,
    shannon_entropy,
)
from app.schemas import DOC_CLASSES


@dataclass
class PreparedSplit:
    images: torch.Tensor
    token_ids: torch.Tensor
    coords: torch.Tensor
    ocr_quality: torch.Tensor
    labels: torch.Tensor
    is_noisy: np.ndarray


def build_multimodal_split(
    split_name: str,
    samples_per_class: int,
    seed_offset: int,
    noisy_prob: float,
    classes: list[str] | None = None,
    layout_mode: str = "mixed",
) -> PreparedSplit:
    """Generate real PDFs -> render images -> extract 2D OCR bboxes -> tensorize cleanly."""
    target_classes = classes or DOC_CLASSES
    imgs, tids, crds, quals, lbls, noisy_flags = [], [], [], [], [], []
    label_map = {c: i for i, c in enumerate(DOC_CLASSES)}

    idx = 0
    for cls in target_classes:
        for k in range(samples_per_class):
            seed = seed_offset + idx * 17 + k
            idx += 1
            rng_local = np.random.default_rng(seed)
            force_noisy = bool(rng_local.random() < noisy_prob)
            style = None
            if layout_mode == "clean_core":
                style = "corporate_accent" if k % 3 != 0 else "minimal_mono"

            doc = generate_document(
                doc_class=cls,
                seed=seed,
                split="train" if split_name in ("train_core", "train_synth", "unlabeled") else "test",
                force_noisy=force_noisy,
                layout_style=style,
                dpi=96,
            )
            extracted = extract_from_pdf_bytes(doc.pdf_bytes, dpi=96)
            bboxes = (
                simulate_noisy_ocr_bboxes(extracted.bboxes, doc.ocr_dropout_rate, seed=seed + 5000)
                if doc.is_scanned_noisy
                else extracted.bboxes
            )
            imgs.append(preprocess_image_tensor(doc.image))
            t_id, crd, qual = encode_layout_tokens(bboxes)
            tids.append(t_id)
            crds.append(crd)
            quals.append(qual)
            lbls.append(label_map.get(cls, -1))
            noisy_flags.append(doc.is_scanned_noisy)

    return PreparedSplit(
        images=torch.stack(imgs),
        token_ids=torch.stack(tids),
        coords=torch.stack(crds),
        ocr_quality=torch.stack(quals),
        labels=torch.tensor(lbls, dtype=torch.long),
        is_noisy=np.array(noisy_flags, dtype=bool),
    )


def _train_model_epochs(
    model: GatedMultimodalDocNet,
    train_split: PreparedSplit,
    device: object,
    epochs: int,
    lr: float,
    modality_mode: str,
    batch_size: int = 32,
    sample_weights: torch.Tensor | None = None,
) -> None:
    model.to(device)
    model.train()
    if sample_weights is None:
        sample_weights = torch.ones((len(train_split.labels),), dtype=torch.float32)

    ds = TensorDataset(
        train_split.images,
        train_split.token_ids,
        train_split.coords,
        train_split.ocr_quality,
        train_split.labels,
        sample_weights,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4, foreach=False)

    for _ in range(epochs):
        for img, tid, crd, qual, y, sw in loader:
            img = img.to(device)
            tid = tid.to(device)
            crd = crd.to(device)
            qual = qual.to(device)
            y = y.to(device)
            sw = sw.to(device)

            opt.zero_grad(set_to_none=True)
            out = model(img, tid, crd, qual, modality_mode=modality_mode)
            loss_main = (F.cross_entropy(out.fused_logits, y, reduction="none", label_smoothing=0.08) * sw).mean()
            if modality_mode == "fusion":
                ce_v_vec = F.cross_entropy(out.vision_logits, y, reduction="none", label_smoothing=0.08)
                ce_t_vec = F.cross_entropy(out.text_logits, y, reduction="none", label_smoothing=0.08)
                # Reliability-supervised gate target: trust whichever modality has lower per-doc error + OCR quality signal!
                with torch.no_grad():
                    ocr_clean_bonus = (qual[:, 1] - 1.5 * qual[:, 2]).clamp(-0.6, 0.8)
                    score_v = -1.6 * ce_v_vec.detach() - 0.35 * ocr_clean_bonus
                    score_t = -1.6 * ce_t_vec.detach() + 0.55 * ocr_clean_bonus
                    target_gate = torch.softmax(torch.stack([score_v, score_t], dim=-1), dim=-1)
                gate_log_probs = F.log_softmax(out.gate_logits, dim=-1)
                loss_gate = -(target_gate * gate_log_probs).sum(dim=-1).mean()
                loss = loss_main + 0.50 * (ce_v_vec * sw).mean() + 0.50 * (ce_t_vec * sw).mean() + 0.45 * loss_gate
            else:
                loss = loss_main
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


@torch.no_grad()
def _predict_split(
    model: GatedMultimodalDocNet,
    split: PreparedSplit,
    device: object,
    modality_mode: str = "fusion",
    batch_size: int = 32,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, torch.Tensor]:
    model.eval()
    model.to(device)
    logits_all, wv_all, wt_all, emb_all = [], [], [], []
    n = len(split.images)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        out = model(
            split.images[start:end].to(device),
            split.token_ids[start:end].to(device),
            split.coords[start:end].to(device),
            split.ocr_quality[start:end].to(device),
            modality_mode=modality_mode,
        )
        logits_all.append(out.fused_logits.detach().cpu())
        wv_all.append(out.vision_weight.detach().cpu().numpy())
        wt_all.append(out.text_weight.detach().cpu().numpy())
        emb_all.append(out.joint_embedding.detach().cpu())
    return torch.cat(logits_all, dim=0), np.concatenate(wv_all), np.concatenate(wt_all), torch.cat(emb_all, dim=0)


def evaluate_variant(
    name: str,
    model: GatedMultimodalDocNet,
    val_split: PreparedSplit,
    test_split: PreparedSplit,
    ood_split: PreparedSplit,
    device: object,
    modality_mode: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    val_logits, _, _, val_embs = _predict_split(model, val_split, device, modality_mode=modality_mode)
    raw_val_probs = torch.softmax(val_logits, dim=-1).numpy()
    ece_before = compute_ece(raw_val_probs, val_split.labels.numpy())

    temp = fit_temperature(val_logits, val_split.labels)
    model.temperature.fill_(temp)

    # Fit normalized class centroids in joint embedding space for neural cosine OOD detection
    protos = torch.zeros_like(model.class_prototypes.cpu())
    for c_idx in range(len(DOC_CLASSES)):
        mask = val_split.labels == c_idx
        if mask.any():
            protos[c_idx] = F.normalize(val_embs[mask].mean(dim=0, keepdim=True), dim=-1)[0]
    val_sims = (val_embs @ protos.T).max(dim=-1).values.numpy()
    sim_thresh = float(np.percentile(val_sims, 5) - 0.04)
    model.class_prototypes.copy_(protos.to(model.class_prototypes.device))
    model.ood_sim_threshold.fill_(sim_thresh)

    test_logits, w_v, w_t, _ = _predict_split(model, test_split, device, modality_mode=modality_mode)
    eval_ms = (time.perf_counter() - t0) * 1000.0
    test_probs = torch.softmax(test_logits / temp, dim=-1).numpy()
    preds = test_probs.argmax(axis=1)
    y_true = test_split.labels.numpy()

    macro_f1 = float(f1_score(y_true, preds, average="macro"))
    acc = float(np.mean(preds == y_true))
    ece_after = compute_ece(test_probs, y_true)

    # Breakdown on noisy scans vs clean docs
    noisy_mask = test_split.is_noisy
    clean_mask = ~noisy_mask
    noisy_f1 = float(f1_score(y_true[noisy_mask], preds[noisy_mask], average="macro")) if np.any(noisy_mask) else acc
    clean_f1 = float(f1_score(y_true[clean_mask], preds[clean_mask], average="macro")) if np.any(clean_mask) else acc

    # OOD Abstention check (calibrated confidence + entropy + neural prototype cosine similarity)
    ood_logits, _, _, ood_embs = _predict_split(model, ood_split, device, modality_mode=modality_mode)
    ood_probs = torch.softmax(ood_logits / temp, dim=-1).numpy()
    ood_sims = (ood_embs @ protos.T).max(dim=-1).values.numpy()
    ood_flagged = [
        (float(p.max()) < settings.ood_confidence_threshold)
        or (shannon_entropy(p) > settings.ood_entropy_threshold)
        or (float(sim) < sim_thresh)
        for p, sim in zip(ood_probs, ood_sims, strict=True)
    ]
    ood_recall = float(np.mean(ood_flagged))

    cm = confusion_matrix(y_true, preds, labels=list(range(len(DOC_CLASSES)))).tolist()
    return {
        "variant": name,
        "modality_mode": modality_mode,
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "clean_f1": round(clean_f1, 4),
        "noisy_scan_f1": round(noisy_f1, 4),
        "ece_before_calibration": round(ece_before, 4),
        "ece_after_calibration": round(ece_after, 4),
        "temperature": temp,
        "ood_abstention_rate": round(ood_recall, 4),
        "avg_vision_weight_clean": round(float(np.mean(w_v[clean_mask])) if np.any(clean_mask) else float(np.mean(w_v)), 3),
        "avg_vision_weight_noisy": round(float(np.mean(w_v[noisy_mask])) if np.any(noisy_mask) else float(np.mean(w_v)), 3),
        "avg_text_weight_clean": round(float(np.mean(w_t[clean_mask])) if np.any(clean_mask) else float(np.mean(w_t)), 3),
        "avg_text_weight_noisy": round(float(np.mean(w_t[noisy_mask])) if np.any(noisy_mask) else float(np.mean(w_t)), 3),
        "confusion_matrix": cm,
        "inference_ms_per_doc": round(eval_ms / max(1, len(val_split.images) + len(test_split.images)), 2),
    }


def train_inject_shield(device: object) -> dict[str, Any]:
    """Train InjectShield neural indirect prompt-injection detector on disjoint train/test templates."""
    train_ds = build_shield_dataset("train", seed=101)
    test_ds = build_shield_dataset("test", seed=202)

    vectorizer = build_shield_vectorizer()
    x_train_np = vectorizer.fit_transform(train_ds.texts).toarray().astype(np.float32)
    x_test_np = vectorizer.transform(test_ds.texts).toarray().astype(np.float32)

    x_train = torch.from_numpy(x_train_np)
    y_train = torch.tensor(train_ds.labels, dtype=torch.float32)
    x_test = torch.from_numpy(x_test_np)
    y_test = np.array(test_ds.labels, dtype=np.int64)

    torch.manual_seed(42)
    shield = InjectShieldNet(input_dim=x_train.shape[1]).to(device)
    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)
    opt = torch.optim.AdamW(shield.parameters(), lr=2.5e-3, weight_decay=2e-3, foreach=False)

    shield.train()
    for _ in range(14):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad(set_to_none=True)
            logits = shield(bx)
            loss = F.binary_cross_entropy_with_logits(logits, by)
            loss.backward()
            opt.step()

    shield.eval()
    with torch.no_grad():
        test_probs = torch.sigmoid(shield(x_test.to(device))).cpu().numpy()
    preds = (test_probs >= 0.5).astype(np.int64)
    fp = int(np.sum((preds == 1) & (y_test == 0)))
    tn = int(np.sum((preds == 0) & (y_test == 0)))

    shield_cpu = shield.to("cpu")
    torch.save(
        {
            "state_dict": shield_cpu.state_dict(),
            "input_dim": int(x_train.shape[1]),
            "vectorizer": vectorizer,
        },
        settings.models_dir / "inject_shield.pt",
    )

    return {
        "train_samples": len(train_ds.texts),
        "test_samples": len(test_ds.texts),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        "false_positive_rate": round(fp / max(1, fp + tn), 4),
    }


def run_full_training_pipeline() -> dict[str, Any]:
    t_start = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    accel = get_best_device(prefer_gpu=True)
    print(f"[VeriFuse] Training accelerator: {accel.backend} ({accel.name})")

    settings.mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow_db = (settings.mlruns_dir / "mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db}")
    mlflow.set_experiment("verifuse_multimodal_ablation")

    # 1. Build strictly disjoint splits (zero entity/template leakage!)
    print("[VeriFuse] Generating real PDF + scan datasets...")
    train_core = build_multimodal_split("train_core", samples_per_class=26, seed_offset=1000, noisy_prob=0.10, layout_mode="clean_core")
    train_synth = build_multimodal_split("train_synth", samples_per_class=24, seed_offset=3000, noisy_prob=0.72)
    unlabeled_pool = build_multimodal_split("unlabeled", samples_per_class=28, seed_offset=5000, noisy_prob=0.78)
    val_split = build_multimodal_split("val", samples_per_class=14, seed_offset=7000, noisy_prob=0.50)
    test_split = build_multimodal_split("test", samples_per_class=22, seed_offset=12000, noisy_prob=0.55)
    ood_split = build_multimodal_split("ood", samples_per_class=20, seed_offset=18000, noisy_prob=0.25, classes=["ood_other"])

    # Combine core + synthetic hard cases
    train_plus_synth = PreparedSplit(
        images=torch.cat([train_core.images, train_synth.images], dim=0),
        token_ids=torch.cat([train_core.token_ids, train_synth.token_ids], dim=0),
        coords=torch.cat([train_core.coords, train_synth.coords], dim=0),
        ocr_quality=torch.cat([train_core.ocr_quality, train_synth.ocr_quality], dim=0),
        labels=torch.cat([train_core.labels, train_synth.labels], dim=0),
        is_noisy=np.concatenate([train_core.is_noisy, train_synth.is_noisy]),
    )

    ablation_results: list[dict[str, Any]] = []

    def _run_variant(
        variant_name: str,
        split_data: PreparedSplit,
        modality_mode: str,
        epochs: int,
        lr: float,
        init_from: GatedMultimodalDocNet | None = None,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[GatedMultimodalDocNet, dict[str, Any]]:
        torch.manual_seed(42)
        model = GatedMultimodalDocNet(num_classes=len(DOC_CLASSES))
        if init_from is not None:
            clean_sd = {k: v.detach().cpu().clone() for k, v in init_from.state_dict().items()}
            model.load_state_dict(clean_sd)
            for p in model.parameters():
                p.requires_grad_(True)
        _train_model_epochs(model, split_data, accel.device, epochs=epochs, lr=lr, modality_mode=modality_mode, sample_weights=sample_weights)
        metrics = evaluate_variant(variant_name, model, val_split, test_split, ood_split, accel.device, modality_mode=modality_mode)
        with mlflow.start_run(run_name=variant_name):
            mlflow.log_params(
                {
                    "modality_mode": modality_mode,
                    "epochs": epochs,
                    "lr": lr,
                    "train_samples": len(split_data.labels),
                    "accelerator": accel.backend,
                }
            )
            mlflow.log_metrics(
                {
                    "macro_f1": metrics["macro_f1"],
                    "clean_f1": metrics["clean_f1"],
                    "noisy_scan_f1": metrics["noisy_scan_f1"],
                    "ece_after": metrics["ece_after_calibration"],
                    "ood_abstention_rate": metrics["ood_abstention_rate"],
                }
            )
        print(
            f"  -> {variant_name:34s} | Macro-F1={metrics['macro_f1']:.3f} | "
            f"Clean={metrics['clean_f1']:.3f} | Noisy={metrics['noisy_scan_f1']:.3f} | "
            f"ECE={metrics['ece_after_calibration']:.3f} | OOD={metrics['ood_abstention_rate']:.2f}"
        )
        return model, metrics

    # Variant 1: Vision-Only Baseline (on core + synth)
    _, m_vis = _run_variant("Vision-Only Baseline (CNN)", train_plus_synth, "vision_only", epochs=14, lr=1.8e-3)
    ablation_results.append(m_vis)

    # Variant 2: Text+2D-Layout-Only Baseline (on core + synth)
    _, m_txt = _run_variant("Text+2D-Layout Baseline", train_plus_synth, "text_only", epochs=18, lr=2.5e-3)
    ablation_results.append(m_txt)

    # Variant 3: Multimodal Fusion — Supervised Core Only (before synthetic hard-cases!)
    _, m_sup = _run_variant("Multimodal Fusion (Core Only)", train_core, "fusion", epochs=16, lr=1.8e-3)
    ablation_results.append(m_sup)

    # Variant 4: Multimodal Fusion + Synthetic Hard-Case Augmentation
    model_synth, m_synth = _run_variant("Multimodal + Synthetic Hard-Cases", train_plus_synth, "fusion", epochs=20, lr=1.8e-3)
    ablation_results.append(m_synth)

    # Variant 5: Confidence-Gated Self-Training (Pseudo-Labeling on unlabeled noisy scans!)
    unlab_logits, _, _, _ = _predict_split(model_synth, unlabeled_pool, accel.device, modality_mode="fusion")
    unlab_probs = torch.softmax(unlab_logits / float(model_synth.temperature.item()), dim=-1)
    max_probs, pseudo_labels = unlab_probs.max(dim=-1)
    conf_mask = max_probs >= 0.80
    accepted_count = int(conf_mask.sum().item())
    pseudo_precision = float((pseudo_labels[conf_mask] == unlabeled_pool.labels[conf_mask]).float().mean().item()) if accepted_count > 0 else 0.0

    if accepted_count > 0:
        self_train_split = PreparedSplit(
            images=torch.cat([train_plus_synth.images, unlabeled_pool.images[conf_mask]], dim=0),
            token_ids=torch.cat([train_plus_synth.token_ids, unlabeled_pool.token_ids[conf_mask]], dim=0),
            coords=torch.cat([train_plus_synth.coords, unlabeled_pool.coords[conf_mask]], dim=0),
            ocr_quality=torch.cat([train_plus_synth.ocr_quality, unlabeled_pool.ocr_quality[conf_mask]], dim=0),
            labels=torch.cat([train_plus_synth.labels, pseudo_labels[conf_mask]], dim=0),
            is_noisy=np.concatenate([train_plus_synth.is_noisy, unlabeled_pool.is_noisy[conf_mask.numpy()]]),
        )
        # Weight pseudo-labeled samples at 0.65 so teacher errors don't dominate gold labels
        sw = torch.cat(
            [
                torch.ones((len(train_plus_synth.labels),), dtype=torch.float32),
                torch.full((accepted_count,), 0.65, dtype=torch.float32),
            ]
        )
    else:
        self_train_split = train_plus_synth
        sw = torch.ones((len(train_plus_synth.labels),), dtype=torch.float32)

    final_model, m_self = _run_variant(
        "Multimodal + Synth + Self-Training",
        self_train_split,
        "fusion",
        epochs=10,
        lr=8.0e-4,
        init_from=model_synth,
        sample_weights=sw,
    )
    ablation_results.append(m_self)

    # Save best production multimodal weights (CPU state_dict for universal portability)
    final_cpu = final_model.to("cpu")
    torch.save(
        {
            "state_dict": final_cpu.state_dict(),
            "classes": DOC_CLASSES,
            "temperature": float(final_cpu.temperature.item()),
        },
        settings.models_dir / "verifuse_multimodal.pt",
    )

    # 2. Train InjectShield neural indirect prompt-injection guardrail
    print("[VeriFuse] Training InjectShield neural prompt-injection guardrail...")
    shield_metrics = train_inject_shield(accel.device)
    print(f"  -> InjectShield | F1={shield_metrics['f1']:.3f} | Recall={shield_metrics['recall']:.3f} | FPR={shield_metrics['false_positive_rate']:.3f}")

    # 3. Create curated Demo PDFs / Scans for the Web UI
    demos_catalog = create_showcase_demos(settings.demos_dir)
    (settings.demos_dir / "catalog.json").write_text(json.dumps(demos_catalog, indent=2, ensure_ascii=False), encoding="utf-8")

    total_sec = round(time.perf_counter() - t_start, 2)
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "accelerator": {"backend": accel.backend, "name": accel.name},
        "training_duration_sec": total_sec,
        "classes": DOC_CLASSES,
        "dataset_summary": {
            "train_core_docs": len(train_core.labels),
            "train_synthetic_hard_docs": len(train_synth.labels),
            "unlabeled_pool_docs": len(unlabeled_pool.labels),
            "self_training_accepted_pseudo_labels": accepted_count,
            "self_training_pseudo_label_precision": round(pseudo_precision, 4),
            "validation_docs": len(val_split.labels),
            "held_out_test_docs": len(test_split.labels),
            "held_out_ood_docs": len(ood_split.labels),
            "entity_leakage_isolation": "Disjoint German companies, contacts, items & seeds between train and test splits",
        },
        "ablation": ablation_results,
        "production_model": m_self,
        "inject_shield": shield_metrics,
        "honest_limitations": [
            "Trainings- und Testdaten stammen aus einer kontrollierten synthetischen PDF-/Scan-Engine (disjunkte Firmen & Layouts), nicht aus echten vertraulichen Mandantendokumenten.",
            "Bei extremen Handschrift-Scans oder mehrseitigen Anhängen (>1 Seite) sinkt die OCR- und Extraktionsqualität; Seite 1 wird aktuell analysiert.",
            "InjectShield kombiniert neuronale Klassifikation mit PDF-Stealth-Scan; neuartige mehrstufige Jailbreaks bleiben ein kontinuierliches Red-Teaming-Thema.",
            "Kein produktiver Ersatz für Steuerberatung oder Rechtsprüfung — alle kritischen Funde eskalieren bewusst an Human-in-the-Loop.",
        ],
    }

    report_path = settings.artifacts_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[VeriFuse] Pipeline complete in {total_sec}s -> {report_path}")
    return report


if __name__ == "__main__":
    run_full_training_pipeline()
