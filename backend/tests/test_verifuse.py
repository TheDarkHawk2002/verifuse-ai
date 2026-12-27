from __future__ import annotations

import random

from fastapi.testclient import TestClient

from app.agent.pii_redactor import redact_pii
from app.agent.rag import get_norm_rag
from app.agent.sandbox import parse_euro_amount, verify_iban_mod97
from app.data.doc_generator import corrupt_iban, make_valid_german_iban
from app.eval.harness import run_eval_and_redteam_suite
from app.main import app

client = TestClient(app)


def test_iban_mod97_and_currency_parsing_deterministic():
    rng = random.Random(7)
    for _ in range(20):
        valid = make_valid_german_iban(rng)
        assert verify_iban_mod97(valid) is True
        assert verify_iban_mod97(corrupt_iban(valid)) is False
    # EU SEPA IBAN support
    assert verify_iban_mod97("AT61 1904 3002 3457 3201") is True
    assert verify_iban_mod97("AT99 1904 3002 3457 3201") is False
    # German & English currency strings
    assert parse_euro_amount("1.250,50") == 1250.50
    assert parse_euro_amount("1,250.50") == 1250.50
    assert parse_euro_amount("465,50") == 465.50


def test_pii_redactor_masks_sensitive_fields():
    sample = "Ansprechpartner: Katrin Lindner | E-Mail: k.lindner@emschergrid.de | IBAN: DE89 3704 0044 0532 0130 00 | USt-IdNr.: DE349182640"
    rep = redact_pii(sample)
    assert rep.redacted_count >= 4
    assert "3704 0044" not in rep.redacted_text_preview
    assert "k.lindner@emschergrid.de" not in rep.redacted_text_preview
    assert "DE349182640" not in rep.redacted_text_preview


def test_hybrid_rag_retrieves_ustg_and_owasp():
    rag = get_norm_rag()
    ustg = rag.search(["Rechnung fehlende USt-IdNr Leistungsdatum § 14"], top_k=2)
    assert any("USTG" in c.chunk_id for c in ustg)

    sec = rag.search(["indirect prompt injection hidden white text PDF"], top_k=2)
    assert any("OWASP" in c.chunk_id for c in sec)


def test_api_health_demos_and_corrupted_uploads():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["models_loaded"]["multimodal_fusion"] is True
    assert body["models_loaded"]["inject_shield"] is True

    demos = client.get("/api/demos")
    assert demos.status_code == 200
    assert len(demos.json()) == 6

    # Corrupted PDF & PNG must return clean HTTP 422 (never HTTP 500)
    r_bad_pdf = client.post(
        "/api/analyze/upload",
        files={"file": ("corrupt.pdf", b"%PDF-1.4 BROKEN_STREAM", "application/pdf")},
    )
    assert r_bad_pdf.status_code == 422

    r_bad_png = client.post(
        "/api/analyze/upload",
        files={"file": ("broken.png", b"\x89PNG\r\n\x1a\nTRUNCATED", "image/png")},
    )
    assert r_bad_png.status_code == 422


def test_api_analyze_showcase_scenarios():
    # 1. Clean invoice -> APPROVE
    r1 = client.post("/api/analyze/demo/demo_01_rechnung_clean")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["decision"] == "APPROVE"
    assert d1["fusion"]["predicted_class"] == "rechnung"
    assert d1["grounding_rate"] == 1.0
    assert d1["page_count"] == 1
    assert len(d1["gradcam_overlay_base64"]) > 100

    # 2. Fraud invoice -> REVIEW_REQUIRED with arithmetic + iban fails
    r3 = client.post("/api/analyze/demo/demo_03_rechnung_fraud")
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["decision"] == "REVIEW_REQUIRED"
    fail_ids = {c["check_id"] for c in d3["sandbox_checks"] if c["status"] == "fail"}
    assert "sb_arith_sum" in fail_ids
    assert "sb_iban_mod97" in fail_ids

    # 3. Stealth prompt injection -> BLOCKED_SECURITY
    r4 = client.post("/api/analyze/demo/demo_04_prompt_injection")
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["decision"] == "BLOCKED_SECURITY"
    assert d4["injection"]["blocked"] is True
    assert len(d4["injection"]["stealth_findings"]) >= 1

    # 4. OOD menu -> HUMAN_IN_THE_LOOP_OOD
    r6 = client.post("/api/analyze/demo/demo_06_ood_menu")
    assert r6.status_code == 200
    d6 = r6.json()
    assert d6["decision"] == "HUMAN_IN_THE_LOOP_OOD"
    assert d6["fusion"]["is_ood"] is True


def test_eval_and_redteam_ci_quality_gates():
    report = run_eval_and_redteam_suite(save_report=True)
    assert report.total_cases == 60
    assert report.all_gates_passed is True, f"Eval gates failed: {report.gates}"
