# AGENTS.md — Spec-Driven AI Engineering & Verification Contract

This repository applies **Spec-Driven Development** and strict **Harness & Sandbox** separation so AI coding agents and runtime AI agents remain auditable, deterministic where required, and safe in regulated enterprise environments.

## Core Engineering Rules
1. **Deterministic vs. Probabilistic Boundary**
   - Never delegate arithmetic, IBAN Modulo-97 checksums, date ordering, or mandatory § 14 UStG field checks to an LLM.
   - All exact checks MUST run inside `backend/app/agent/sandbox.py` with unit tests.
2. **Defense-in-Depth Before Reasoning**
   - Every uploaded or ingested document passes through `ocr_extractor.py` (stealth/hidden-text layer scan) and `InjectShield` (trained neural prompt-injection classifier) **before** reaching RAG or agent synthesis.
   - PII (`IBAN`, `USt-IdNr`, names, emails, phone numbers) MUST be redacted by `pii_redactor.py` before any external or optional LLM call.
3. **Citation & Grounding Invariant**
   - Every compliance finding returned by `workflow.py` MUST link either to a verified document bounding box (`bbox_id`) or a retrieved regulation chunk (`chunk_id`), or be marked deterministic sandbox output. Zero ungrounded assertions.
4. **Honest ML Evaluation & Zero Data Leakage**
   - Train, validation, unlabeled self-training, held-out test, and OOD datasets MUST use disjoint seeds and isolated document templates/entities.
   - Never fabricate metrics: `backend/artifacts/benchmark_report.json` is generated solely by `python -m app.ml.train_pipeline`.
5. **Mandatory Verification Harness**
   - Before any commit or PR merge:
     - `ruff check backend`
     - `pytest backend/tests` (includes the 44-case Eval & Red-Team Harness gate)
     - `npm run build` in `frontend/` (TypeScript strict check + Vite production bundle)
     - Visual & functional E2E check (`e2e/`)
