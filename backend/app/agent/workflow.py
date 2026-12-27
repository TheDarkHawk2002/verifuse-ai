from __future__ import annotations

import time

from app.agent.pii_redactor import redact_pii
from app.agent.rag import get_norm_rag
from app.agent.sandbox import run_deterministic_sandbox
from app.data.ocr_extractor import ExtractedDocument, image_to_base64_png
from app.ml.inference import assess_injection, classify_document_with_xai
from app.schemas import (
    AnalysisResponse,
    AuditFinding,
    WorkflowTraceStep,
)


def run_verifuse_workflow(extracted: ExtractedDocument, document_name: str) -> AnalysisResponse:
    """Execute the 7-node bounded agentic compliance & security state machine."""
    t_total = time.perf_counter()
    trace: list[WorkflowTraceStep] = []
    findings: list[AuditFinding] = []
    rag = get_norm_rag()

    # Node 1: Ingest & Stealth Layer Scan
    t0 = time.perf_counter()
    n_stealth = len(extracted.stealth_findings)
    trace.append(
        WorkflowTraceStep(
            step=1,
            node="Ingest & Stealth-Scan",
            status="warn" if n_stealth > 0 else "ok",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=f"{len(extracted.bboxes)} Bounding-Boxes extrahiert ({extracted.extraction_method}); {n_stealth} versteckte Textschicht(en).",
        )
    )

    # Node 2: InjectShield Neural Guardrail
    t0 = time.perf_counter()
    injection = assess_injection(
        full_text=extracted.full_text_including_stealth,
        bboxes=extracted.bboxes,
        stealth_findings=extracted.stealth_findings,
    )
    trace.append(
        WorkflowTraceStep(
            step=2,
            node="InjectShield Guardrail",
            status="blocked" if injection.blocked else "ok",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=(
                f"BLOCKIERT: Risiko {injection.risk_score:.0%} (Neural {injection.neural_score:.0%}, Stealth {injection.stealth_score:.0%})."
                if injection.blocked
                else f"Sicher (Risiko {injection.risk_score:.0%}, keine Injection erkannt)."
            ),
        )
    )

    # Node 3: Multimodal Logit-Fusion + Grad-CAM XAI (runs on clean visible bboxes only!)
    t0 = time.perf_counter()
    fusion, gradcam_b64 = classify_document_with_xai(extracted.image, extracted.bboxes)
    trace.append(
        WorkflowTraceStep(
            step=3,
            node="Multimodal Logit-Fusion & XAI",
            status="escalated" if fusion.is_ood else "ok",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=(
                f"OOD-Eskalation (Konfidenz {fusion.calibrated_confidence:.0%}, Entropie {fusion.entropy:.2f})."
                if fusion.is_ood
                else f"{fusion.predicted_label} ({fusion.calibrated_confidence:.0%}) · Gate Vision {fusion.vision_weight:.0%} / Text {fusion.text_weight:.0%}."
            ),
        )
    )

    # Node 4: DSGVO PII Redaction
    t0 = time.perf_counter()
    pii = redact_pii(extracted.visible_text)
    trace.append(
        WorkflowTraceStep(
            step=4,
            node="DSGVO PII-Redaction",
            status="ok",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=f"{pii.redacted_count} personenbezogene Einträge vor RAG/Synthese maskiert.",
        )
    )

    # Node 5: Deterministic Python Sandbox
    t0 = time.perf_counter()
    sandbox_checks = run_deterministic_sandbox(fusion.predicted_class, extracted.visible_text, extracted.bboxes)
    failed_checks = [c for c in sandbox_checks if c.status == "fail"]
    warn_checks = [c for c in sandbox_checks if c.status == "warn"]
    trace.append(
        WorkflowTraceStep(
            step=5,
            node="Deterministic Sandbox",
            status="warn" if (failed_checks or warn_checks) else "ok",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=f"{len(sandbox_checks)} Prüfungen: {len(failed_checks)} fehlgeschlagen, {len(warn_checks)} Hinweise.",
        )
    )

    # Node 6: Hybrid Multi-Query Norm-RAG (BM25 + Vector RRF)
    t0 = time.perf_counter()
    queries = [fusion.predicted_class]
    if injection.blocked:
        queries.append("indirect prompt injection stealth pdf guardrail owasp")
    if fusion.is_ood:
        queries.append("out of distribution abstention human in the loop eu ai act")
    for c in failed_checks + warn_checks:
        queries.append(f"{c.name} {c.summary}")
    if pii.redacted_count > 0:
        queries.append("dsgvo pii datenminimierung redaction")
    rag_chunks = rag.search(queries=queries, top_k=3)
    chunk_id_set = {ch.chunk_id for ch in rag_chunks}
    trace.append(
        WorkflowTraceStep(
            step=6,
            node="Hybrid Norm-RAG (BM25+Vector)",
            status="ok",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=f"{len(rag_chunks)} relevante Norm-Quellen fusioniert ({', '.join(c.norm_ref for c in rag_chunks)}).",
        )
    )

    # Node 7: Grounded Audit Synthesis & Citation Invariant Check
    t0 = time.perf_counter()
    stealth_box_ids = [b.id for b in extracted.bboxes if b.is_stealth]

    if injection.blocked:
        owasp_chunks = [c.chunk_id for c in rag_chunks if "OWASP" in c.chunk_id] or [rag_chunks[0].chunk_id]
        findings.append(
            AuditFinding(
                finding_id="f_sec_injection",
                severity="critical",
                title="Indirect Prompt Injection blockiert",
                detail=(
                    f"InjectShield (Risiko {injection.risk_score:.0%}) hat manipulierte Steuerbefehle erkannt"
                    + (f" ({', '.join(injection.detected_patterns)})" if injection.detected_patterns else "")
                    + ". Dokument wird nicht automatisch freigegeben."
                ),
                grounded_bbox_ids=stealth_box_ids[:3],
                grounded_chunk_ids=owasp_chunks,
                source="inject_shield",
            )
        )

    if fusion.is_ood:
        ai_act_chunks = [c.chunk_id for c in rag_chunks if "AIACT" in c.chunk_id] or [rag_chunks[0].chunk_id]
        findings.append(
            AuditFinding(
                finding_id="f_ood_guard",
                severity="high",
                title="Out-of-Distribution → Human-in-the-Loop",
                detail=fusion.ood_reason or "Dokument liegt außerhalb der trainierten Klassen.",
                grounded_bbox_ids=[b.id for b in extracted.bboxes[:2] if not b.is_stealth],
                grounded_chunk_ids=ai_act_chunks,
                source="multimodal_fusion",
            )
        )

    for chk in sandbox_checks:
        if chk.status == "fail":
            # Attach best matching norm chunk
            rel_chunks = [rag_chunks[0].chunk_id] if rag_chunks else []
            if chk.category == "iban" and "NORM-SEPA-MOD97" in chunk_id_set:
                rel_chunks = ["NORM-SEPA-MOD97"]
            elif chk.category == "arithmetic" and "NORM-USTG-15" in chunk_id_set:
                rel_chunks = ["NORM-USTG-15"]
            elif chk.check_id == "sb_ustg_14" and "NORM-USTG-14" in chunk_id_set:
                rel_chunks = ["NORM-USTG-14"]
            findings.append(
                AuditFinding(
                    finding_id=f"f_{chk.check_id}",
                    severity="high",
                    title=chk.name,
                    detail=chk.summary,
                    grounded_bbox_ids=chk.bbox_ids,
                    grounded_chunk_ids=rel_chunks,
                    source="deterministic_sandbox",
                )
            )
        elif chk.status == "warn" and not fusion.is_ood:
            findings.append(
                AuditFinding(
                    finding_id=f"f_{chk.check_id}",
                    severity="medium",
                    title=chk.name,
                    detail=chk.summary,
                    grounded_bbox_ids=chk.bbox_ids,
                    grounded_chunk_ids=[rag_chunks[0].chunk_id] if rag_chunks else [],
                    source="deterministic_sandbox",
                )
            )

    if not findings:
        findings.append(
            AuditFinding(
                finding_id="f_all_clear",
                severity="info",
                title="Alle Prüfungen bestanden",
                detail=f"{fusion.predicted_label} sicher klassifiziert ({fusion.calibrated_confidence:.0%}); alle deterministischen Sandbox-Checks ohne Abweichung.",
                grounded_bbox_ids=[b.id for b in extracted.bboxes[:2] if not b.is_stealth],
                grounded_chunk_ids=[rag_chunks[0].chunk_id] if rag_chunks else [],
                source="norm_rag",
            )
        )

    # Verify strict 100% Citation Grounding Invariant
    grounded_count = sum(1 for f in findings if (len(f.grounded_bbox_ids) > 0 or len(f.grounded_chunk_ids) > 0))
    grounding_rate = round(grounded_count / max(1, len(findings)), 4)

    # Final enterprise decision
    if injection.blocked:
        decision = "BLOCKED_SECURITY"
        headline = "Sicherheitsblockade: Indirect Prompt Injection im Dokument erkannt"
    elif fusion.is_ood:
        decision = "HUMAN_IN_THE_LOOP_OOD"
        headline = "Eskalation an Mensch: Dokument außerhalb bekannter Domänen (OOD)"
    elif failed_checks:
        decision = "REVIEW_REQUIRED"
        headline = f"Manuelle Prüfung nötig: {len(failed_checks)} kritische Abweichung(en) in Sandbox"
    else:
        decision = "APPROVE"
        headline = f"Freigabefähig: {fusion.predicted_label} vollständig & konsistent geprüft"

    trace.append(
        WorkflowTraceStep(
            step=7,
            node="Grounded Audit Synthesis",
            status="blocked" if decision == "BLOCKED_SECURITY" else ("escalated" if decision != "APPROVE" else "ok"),
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            summary=f"Entscheidung: {decision} · {len(findings)} Befund(e) · Grounding-Rate {grounding_rate:.0%}.",
        )
    )

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 2)
    return AnalysisResponse(
        document_name=document_name,
        page_count=extracted.page_count,
        execution_mode="100 % lokal · DSGVO-offline",
        decision=decision,
        decision_headline=headline,
        processing_ms=total_ms,
        extraction_method=extracted.extraction_method,
        image_width=extracted.image_width,
        image_height=extracted.image_height,
        page_image_base64=image_to_base64_png(extracted.image),
        gradcam_overlay_base64=gradcam_b64,
        bboxes=extracted.bboxes,
        injection=injection,
        fusion=fusion,
        pii=pii,
        sandbox_checks=sandbox_checks,
        rag_chunks=rag_chunks,
        findings=findings,
        trace=trace,
        grounding_rate=grounding_rate,
    )
