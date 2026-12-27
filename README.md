# VeriFuse AI

**Multimodal Document Intelligence, Self-Training & Agentic Compliance Harness**

VeriFuse AI ist eine produktionsnahe Document-AI- und Compliance-Plattform für deutsche Geschäfts- und Logistikdokumente (**Rechnungen nach § 14 UStG, CMR-Frachtbriefe, Lieferscheine, DORA/ISO-Compliance-Nachweise, Dienstleistungsverträge**).

Im Unterschied zu einfachen LLM-Wrappern trainiert VeriFuse AI **zwei eigene PyTorch-Modelle** (auf AMD Radeon RX 6600 via DirectML; portabel auf CUDA & CPU), trennt strikt zwischen **probabilistischer KI und deterministischer Prüf-Sandbox** und schützt die Pipeline durch ein **60-Case Automated Eval- & Red-Team-Harness (9 CI-Gates)** gegen versteckte Indirect Prompt Injections (weiße/hellgraue Mikro-Schrift, PDF-Metadaten, Social Engineering, Spaced/Leetspeak/Zero-Width-Obfuscation) sowie Out-of-Distribution-Halluzinationen.

---

## Live-Eindrücke

| XAI Document Inspector (CMR-Scan + Grad-CAM) | InjectShield: Versteckte Prompt-Injection blockiert |
|---|---|
| ![XAI CMR Scan](docs/screenshots/01_xai_cmr_scan.png) | ![Prompt Injection Blocked](docs/screenshots/02_security_prompt_injection.png) |

| Training & Self-Training Lab (MLflow Ablation) | 60-Case Eval- & Red-Team-Harness (9 CI-Gates) |
|---|---|
| ![Training Lab](docs/screenshots/03_training_ablation_lab.png) | ![Eval Red Team Harness](docs/screenshots/04_eval_redteam_harness.png) |

---

## Architektur (7-Node Bounded State Machine · 100 % lokal / DSGVO-offline)

```mermaid
flowchart LR
    A[PDF / Scan Upload] --> B[1. PyMuPDF + RapidOCR\nStealth-Layer & Metadaten-Scan]
    B --> C[2. InjectShield Guardrail\nDe-Obfuscation + PyTorch MLP]
    C --> D[3. GatedMultimodalDocNet\nVision-CNN + Text/2D-BBox\nGrad-CAM + OOD-Prototypen]
    D --> E[4. DSGVO PII-Redaction\nIBAN / USt-IdNr / Mail / Name]
    E --> F[5. Deterministic Sandbox\nDE-Format · Positionen · SEPA · Ablaufdatum]
    F --> G[6. Hybrid Norm-RAG\nBM25 + TF-IDF Cosine RRF]
    G --> H[7. Grounded Audit Synthesis\n100% Citation-Grounding]
```

---

## Trainierte Modelle & Reproduzierbare Benchmarks (v2.0)

Alle Läufe wurden mit **strikt disjunkten Firmen, Ansprechpartnern, Positionen und Seeds** zwischen Train/Val und Held-out-Testset (`110 Test-Dokumente + 20 OOD-Dokumente`) auf einer **AMD Radeon RX 6600 (PyTorch DirectML)** trainiert und in **MLflow (SQLite)** protokolliert ([benchmark_report.json](backend/artifacts/benchmark_report.json)):

### 1. Multimodale Ablation- & Self-Training-Studie (`GatedMultimodalDocNet`)

| Modellvariante | Macro-F1 | Saubere PDFs | Verrauschte Scans | ECE (kalibriert) | OOD-Eskalation |
|---|---:|---:|---:|---:|---:|
| Vision-Only Baseline (Residual CNN) | `94.6 %` | `98.0 %` | `92.6 %` | `0.154` | `90 %` |
| Text + 2D-Layout Baseline | `89.8 %` | `98.1 %` | `83.5 %` | `0.126` | `70 %` |
| Multimodal Fusion (Core Only) | `89.7 %` | `92.8 %` | `87.2 %` | `0.164` | `70 %` |
| Multimodal + Synthetic Hard-Cases | `96.4 %` | `100.0 %` | `93.8 %` | `0.124` | `90 %` |
| **Multimodal + Synth + Self-Training** | **`97.3 %`** | **`100.0 %`** | **`95.5 %`** | **`0.103`** | **`100 %`** |

- **Echte dynamische Gate-Adaption (ohne Bypass-Kollaps):** Saubere Shared-Templates `29 % Vision / 71 % Text` → Verrauschte Scans `39 % Vision / 61 % Text` → Leeres OCR `96 % Vision / 4 % Text` → Leeres Bild `4 % Vision / 96 % Text` (`92 %` Konfidenz).

### 2. Neural Indirect Prompt-Injection Guardrail (`InjectShieldNet`)
- **Architektur:** Unicode-/Spaced-Letter-/Leetspeak-Normalizer → Char-3–5-Gram TF-IDF (`1.792` Features) → PyTorch `LayerNorm`-MLP + PDF-Stealth-Scan (Niedrigkontrast `#E3E3E3`+, Mikro-Schrift `≤ 4.5pt`, PDF-Metadaten `/Subject`, `/Keywords`).
- **Held-out Adversarial Split (`250` Beispiele):** **`F1 = 97.4 %`**, **`Precision = 100.0 %`**, **`Recall = 95.0 %`**, **`False-Positive-Rate = 0.0 %`**.

### 3. Automated Eval- & Red-Team CI Quality Gates (`60` End-to-End-Fälle · `59/60 = 98.3 %`)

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
python -m app.ml.train_pipeline   # Trainiert alle 5 Ablation-Stufen + InjectShield + MLflow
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
- Trainings- und Testdaten stammen aus einer kontrollierten synthetischen PDF-/Scan-Engine (disjunkte Entitäten & Shared-Templates), nicht aus echten vertraulichen Mandantendokumenten.
- Analysiert wird aktuell Seite 1 (bei mehrseitigen PDFs weist die UI dies explizit aus); handschriftliche und mehrseitige Anhänge sind als nächste Ausbaustufe vorgesehen.
- Kein Ersatz für Steuer- oder Rechtsberatung — alle kritischen Funde sowie OOD-Fälle eskalieren bewusst an **Human-in-the-Loop**.

Weitere Details: [docs/architecture.md](docs/architecture.md) · [docs/spec_driven_workflow.md](docs/spec_driven_workflow.md) · [AGENTS.md](AGENTS.md).
