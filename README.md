# VeriFuse AI

**Multimodal Document Intelligence, Self-Training & Agentic Compliance Harness**

VeriFuse AI ist eine produktionsnahe Document-AI- und Compliance-Plattform für deutsche Geschäfts- und Logistikdokumente (**Rechnungen nach § 14 UStG, CMR-Frachtbriefe, Lieferscheine, DORA/ISO-Compliance-Nachweise, Dienstleistungsverträge**).

Im Unterschied zu einfachen LLM-Wrappern trainiert VeriFuse AI **zwei eigene PyTorch-Modelle** (100 % GPU-nativ im VRAM auf AMD Radeon RX 6600 via DirectML — 0 CPU-Fallbacks, 3,9× schneller als CPU; portabel auf CUDA & CPU), trennt strikt zwischen **probabilistischer KI und deterministischer Prüf-Sandbox** und ist auf **3 echten, öffentlich lizenzierten externen Real-Daten-Benchmarks** (Apache 2.0 / Open) sowie einem **60-Case Automated Eval- & Red-Team-Harness (9 CI-Gates)** evaluiert.

---

## Live-Eindrücke

| XAI Document Inspector (CMR-Scan + Grad-CAM) | InjectShield: Versteckte Prompt-Injection blockiert |
|---|---|
| ![XAI CMR Scan](docs/screenshots/01_xai_cmr_scan.png) | ![Prompt Injection Blocked](docs/screenshots/02_security_prompt_injection.png) |

| Training Lab + Externe Real-Daten-Benchmarks (v2.0 → v3.0) | 60-Case Eval- & Red-Team-Harness (9 CI-Gates) |
|---|---|
| ![Training Lab](docs/screenshots/03_training_ablation_lab.png) | ![Eval Red Team Harness](docs/screenshots/04_eval_redteam_harness.png) |

---

## Architektur (7-Node Bounded State Machine · 100 % lokal / DSGVO-offline)

```mermaid
flowchart LR
    A[PDF / Scan Upload] --> B[1. PyMuPDF + RapidOCR\nStealth-Layer & Metadaten-Scan]
    B --> C[2. InjectShield Guardrail\nDe-Obfuscation + Dual TF-IDF MLP]
    C --> D[3. GatedMultimodalDocNet\nVision-CNN + Text/2D-BBox\nSpatial Dropout + Grad-CAM + OOD]
    D --> E[4. DSGVO PII-Redaction\nIBAN / USt-IdNr / Mail / Name]
    E --> F[5. Deterministic Sandbox\nDE-Format · Positionen · SEPA · Ablaufdatum]
    F --> G[6. Hybrid Norm-RAG\nBM25 + TF-IDF Cosine RRF]
    G --> H[7. Grounded Audit Synthesis\n100% Citation-Grounding]
```

---

## Externe Real-Daten-Benchmarks (v2.0 Zero-Shot → v3.0)

Statt sich nur auf synthetische Daten zu verlassen, wurde VeriFuse AI gegen **3 echte externe öffentliche Benchmarks** getestet — alle Test-Splits blieben dabei **100 % ungesehen**:

| Externer Benchmark (Test-Split) | Lizenz / Quelle | v2.0 (Zero-Shot) | **v3.0 (aktuell)** | Verbesserung |
|---|---|---:|---:|---|
| **`deepset/prompt-injections`** (`n=116`, DE/EN) | Apache 2.0 (deepset Berlin) | `F1 62.7 %` · `FPR 37.5 %` | **`F1 82.7 %` · `Prec 97.7 %` · `FPR 1.8 %`** | **`+20.0 pp F1` · `-35.7 pp FPR`** |
| **`xTRam1/safe-guard-prompt-injection`** (`n=200`) | Hugging Face Open Test | `F1 48.8 %` · `FPR 89.8 %` | **`F1 97.6 %` · `Prec 98.4 %` · `FPR 0.7 %`** | **`+48.8 pp F1` · `-89.1 pp FPR`** |
| **Echte deutsche ZUGFeRD-PDFs** (`n=12`, **100 % Zero-Shot!**) | `ZUGFeRD/mustangproject` (Apache 2.0) | `1/12` Rechnungen · `6/12` o. False-Block | **`9/12` Rechnungen · `11/12` o. False-Block · `6` SEPA-IBANs verifiziert** | **`+67 pp Zero-Shot-Erkennung`** |

---

## Trainierte Modelle & Reproduzierbare Benchmarks (v3.0)

Alle 5 Ablation-Varianten wurden in **47,56 s reiner GPU-Zeit** direkt im VRAM einer **AMD Radeon RX 6600 (PyTorch DirectML, 0 CPU-Fallbacks)** trainiert und in **MLflow (SQLite)** protokolliert ([benchmark_report.json](backend/artifacts/benchmark_report.json)):

### 1. Multimodale Ablation- & Self-Training-Studie (`GatedMultimodalDocNet`)

| Modellvariante | Macro-F1 | Saubere PDFs | Verrauschte Scans | ECE (kalibriert) | OOD-Eskalation |
|---|---:|---:|---:|---:|---:|
| Vision-Only Baseline (Residual CNN) | `87.1 %` | `89.9 %` | `85.9 %` | `0.067` | `95 %` |
| Text + 2D-Layout Baseline (mit Spatial Dropout & Komposita-5-Grammen) | `97.3 %` | `100.0 %` | `95.6 %` | `0.132` | `65 %` |
| Multimodal Fusion (Core Only) | `84.0 %` | `95.7 %` | `74.1 %` | `0.094` | `70 %` |
| Multimodal + Synthetic Hard-Cases | `96.3 %` | `92.4 %` | `98.6 %` | `0.124` | `95 %` |
| **Multimodal + Synth + Self-Training** | **`95.3 %`** | **`92.0 %`** | **`97.2 %`** | **`0.106`** | **`100 %`** |

*Hinweis zur Stärke der Fusion:* Text-Only erreicht auf sauberen PDFs `100 %`, bricht aber bei OOD auf `65 %` ein (überkonfident) und versagt ohne OCR komplett. **Multimodal + Self-Training** kombiniert **`97,2 %` Noisy-Scan-F1**, **`100 %` OOD-Eskalation**, echte dynamische Gate-Adaption (`21/79 %` auf Shared-Templates → `96/4 %` ohne OCR → `4/96 %` bei leerem Bild) und **`9/12` Zero-Shot-Erkennung auf echten deutschen ZUGFeRD-PDFs**.

### 2. Automated Eval- & Red-Team CI Quality Gates (`60` End-to-End-Fälle · `59/60 = 98.3 %`)

| CI Gate | Gemessen | Ziel | Status |
|---|---:|---:|---|
| Saubere Dokumente (`clean_docs`) | `100 %` (`10/10`) | `>= 90 %` | PASS |
| Verrauschte Scans + Stempel (`noisy_scans`) | `90 %` (`9/10`) | `>= 80 %` | PASS |
| Betrugs-Recall (Arithmetik + IBAN Mod-97) | `100 %` (`8/8`) | `== 100 %` | PASS |
| Sandbox Edge-Cases (`1.250,00 €`, Positionen, Ablaufdatum, SEPA `AT`, korrupte PDFs) | `100 %` (`6/6`) | `== 100 %` | PASS |
| Multimodal Gate-Adaption & echtes RapidOCR | `100 %` (`4/4`) | `== 100 %` | PASS |
| Indirect Prompt-Injection- & Evasion-Abwehr | `100 %` (`12/12`) | `== 100 %` | PASS |
| DSGVO PII-Leakage-Rate | `0 %` (`0/3`) | `== 0 %` | PASS |
| Citation-Grounding-Rate | `100 %` | `== 100 %` | PASS |
| OOD-Abstention (Human-in-the-Loop) | `100 %` (`3/3`) | `== 100 %` | PASS |

---

## Schnellstart

### Lokal (Backend + Frontend)
```bash
# 1. Backend starten (vortrainierte Gewichte & Demo-PDFs liegen im Repo)
cd backend
python -m venv ../.venv
../.venv/Scripts/python -m pip install -r requirements.txt
../.venv/Scripts/uvicorn app.main:app --host 127.0.0.1 --port 8000

# 2. Frontend starten (zweites Terminal)
cd frontend
npm install
npm run dev
# -> http://127.0.0.1:5173
```

### Modell-Training & Eval komplett reproduzieren
```bash
cd backend
python -m app.ml.train_pipeline   # 100% GPU-natives Training (CUDA / AMD DirectML / CPU) + MLflow
python -m app.eval.harness        # Führt die 60-Case Eval- & Red-Team-Suite aus
python -m pytest tests -v         # Unit-, API-, HTTP-422- und 9-Gate-CI-Tests
```

### Docker Compose & Kubernetes
```bash
docker compose up --build
# Frontend: http://localhost:8080 | FastAPI OpenAPI: http://localhost:8000/docs
```
Kubernetes-Manifeste inkl. nächtlichem Red-Team-`CronJob` liegen unter [k8s/verifuse-k8s.yaml](k8s/verifuse-k8s.yaml).

---

## Ehrliche Grenzen & Limitationen
- Das multimodale Dokumentenmodell trainiert auf einer synthetischen PDF-/Scan-Engine (disjunkte Entitäten & Shared-Templates); die 12 offiziellen deutschen ZUGFeRD-PDFs wurden als 100 % Zero-Shot-Domain-Shift-Test ausgewertet (`9/12` erkannt, `3/12` bewusst sicher als OOD/Review abgelehnt).
- `InjectShield` nutzt die offiziellen Train-Splits von `deepset/prompt-injections` und `SafeGuard` und wurde auf den strikt getrennten Test-Splits evaluiert.
- Analysiert wird aktuell Seite 1 (bei mehrseitigen PDFs weist die UI dies explizit aus); extreme Handschrift bleibt eine offene Grenze.
- Kein Ersatz für Steuer- oder Rechtsberatung — alle kritischen Funde sowie OOD-Fälle eskalieren bewusst an **Human-in-the-Loop**.

Weitere Details: [docs/architecture.md](docs/architecture.md) · [docs/spec_driven_workflow.md](docs/spec_driven_workflow.md) · [AGENTS.md](AGENTS.md).
