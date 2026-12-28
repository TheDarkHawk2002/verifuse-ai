# VeriFuse AI

Multimodale Document-AI- & Compliance-Plattform für deutsche Geschäfts- und Logistikdokumente (**Rechnungen, CMR-Frachtbriefe, Lieferscheine, DORA/ISO-Nachweise, Verträge**).

- **2 trainierte PyTorch-Modelle** (AMD RX 6600 DirectML, 0 CPU-Fallbacks · CUDA/CPU portabel)
- **Deterministische Sandbox** getrennt von probabilistischer KI (Arithmetik, SEPA-IBAN, § 14 UStG, Ablaufdaten)
- **Red-Team-Schutz** gegen versteckte PDF-Prompt-Injections + **60-Case CI-Harness (9 Gates)**
- **100 % lokal / DSGVO-offline** (PII-Redaction + Hybrid Norm-RAG mit 100 % Citation-Grounding)

---

## Screenshots

| XAI Document Inspector (Grad-CAM + OCR) | InjectShield (Stealth-Angriff blockiert) |
|---|---|
| ![XAI CMR Scan](docs/screenshots/01_xai_cmr_scan.png) | ![Prompt Injection Blocked](docs/screenshots/02_security_prompt_injection.png) |

| Training Lab & Externe Real-Daten-Benchmarks | 60-Case Eval- & Red-Team-Harness |
|---|---|
| ![Training Lab](docs/screenshots/03_training_ablation_lab.png) | ![Eval Red Team Harness](docs/screenshots/04_eval_redteam_harness.png) |

---

## Pipeline

```mermaid
flowchart LR
    A[PDF / Scan] --> B[PyMuPDF + RapidOCR\nStealth- & Metadaten-Scan]
    B --> C[InjectShield\nPyTorch MLP]
    C --> D[GatedMultimodalDocNet\nVision + Text/2D-BBox + Grad-CAM]
    D --> E[DSGVO PII-Redaction]
    E --> F[Deterministic Sandbox\nMathe · SEPA · §14 UStG]
    F --> G[Hybrid Norm-RAG\nBM25 + Vector RRF]
    G --> H[Grounded Audit Report]
```

---

## Externe Real-Daten-Benchmarks (Test-Splits ungesehen)

| Benchmark | v2.0 Zero-Shot | **v3.0** |
|---|---:|---:|
| **`deepset/prompt-injections`** (`n=116`, Apache 2.0) | `62.7 % F1` · `37.5 % FPR` | **`82.7 % F1` · `1.8 % FPR`** |
| **`SafeGuard Prompt-Injection`** (`n=200`) | `48.8 % F1` · `89.8 % FPR` | **`97.6 % F1` · `0.7 % FPR`** |
| **Echte DE ZUGFeRD-PDFs** (`n=12`, **100 % Zero-Shot**) | `1/12` Rechnungen | **`9/12` Rechnungen · `11/12` o. False-Block** |

---

## Ablation (`47.6 s` GPU-Training · AMD RX 6600 · MLflow)

| Modell | Macro-F1 | Noisy Scans | ECE | OOD |
|---|---:|---:|---:|---:|
| Vision-Only (CNN) | `87.1 %` | `85.9 %` | `0.067` | `95 %` |
| Text + 2D-Layout | `97.3 %` | `95.6 %` | `0.132` | `65 %` |
| Multimodal (Core Only) | `84.0 %` | `74.1 %` | `0.094` | `70 %` |
| + Synthetic Hard-Cases | `96.3 %` | `98.6 %` | `0.124` | `95 %` |
| **+ Self-Training** | **`95.3 %`** | **`97.2 %`** | **`0.106`** | **`100 %`** |

**CI Quality Gates (`59/60` = `98.3 %`, `9/9` grün):** Clean `100 %` · Noisy `90 %` · Fraud `100 %` · Sandbox-Edge `100 %` · Gate-Adaption `100 %` · Injection-Abwehr `100 %` (`12/12`) · PII-Leak `0 %` · Grounding `100 %` · OOD `100 %`.

---

## Schnellstart

```bash
# Backend (vortrainierte Gewichte & Demo-PDFs im Repo)
cd backend && python -m venv ../.venv
../.venv/Scripts/python -m pip install -r requirements.txt
../.venv/Scripts/uvicorn app.main:app --host 127.0.0.1 --port 8000

# Frontend
cd frontend && npm install && npm run dev   # http://127.0.0.1:5173

# Training, Eval & Tests
cd backend
python -m app.ml.train_pipeline
python -m pytest tests -v

# Docker
docker compose up --build                   # http://localhost:8080
```

---

## Limitationen
- Multimodales Training nutzt synthetische PDFs/Scans (disjunkte Entitäten); echte ZUGFeRD-PDFs dienen als 100 % Zero-Shot-Test (`9/12`).
- Analysiert aktuell Seite 1 (Mehrseiten-Hinweis in der UI); extreme Handschrift bleibt offen.
- Kein Ersatz für Steuer- oder Rechtsberatung — kritische Funde & OOD eskalieren an Human-in-the-Loop.

Mehr Details: [architecture.md](docs/architecture.md) · [spec_driven_workflow.md](docs/spec_driven_workflow.md) · [AGENTS.md](AGENTS.md) · [k8s/verifuse-k8s.yaml](k8s/verifuse-k8s.yaml)
