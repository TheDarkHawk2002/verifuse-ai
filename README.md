# VeriFuse AI

**Multimodal Document Intelligence, Self-Training & Agentic Compliance Harness**

VeriFuse AI ist eine produktionsnahe Document-AI- und Compliance-Plattform für deutsche Geschäfts- und Logistikdokumente (**Rechnungen nach § 14 UStG, CMR-Frachtbriefe, Lieferscheine, DORA/ISO-Compliance-Nachweise, Dienstleistungsverträge**).

Im Unterschied zu einfachen LLM-Wrappern trainiert VeriFuse AI **zwei eigene PyTorch-Modelle** (auf AMD Radeon RX 6600 via DirectML; portabel auf CUDA & CPU), trennt strikt zwischen **probabilistischer KI und deterministischer Prüf-Sandbox** und schützt die Pipeline durch ein **44-Case Automated Eval- & Red-Team-Harness** gegen versteckte Indirect Prompt Injections (z. B. weiße 2pt-Schrift im PDF) sowie Out-of-Distribution-Halluzinationen.

---

## Live-Eindrücke

| XAI Document Inspector (CMR-Scan + Grad-CAM) | InjectShield: Versteckte Prompt-Injection blockiert |
|---|---|
| ![XAI CMR Scan](docs/screenshots/01_xai_cmr_scan.png) | ![Prompt Injection Blocked](docs/screenshots/02_security_prompt_injection.png) |

| Training & Self-Training Lab (MLflow Ablation) | 44-Case Eval- & Red-Team-Harness (CI Gates) |
|---|---|
| ![Training Lab](docs/screenshots/03_training_ablation_lab.png) | ![Eval Red Team Harness](docs/screenshots/04_eval_redteam_harness.png) |

---

## Architektur (7-Node Bounded State Machine)

```mermaid
flowchart LR
    A[PDF / Scan Upload] --> B[1. PyMuPDF + RapidOCR\n& Stealth-Layer-Scan]
    B --> C[2. InjectShield Guardrail\nPyTorch Char-Ngram MLP]
    C --> D[3. GatedMultimodalDocNet\nVision-CNN + Text/2D-BBox\nGrad-CAM + OOD-Prototypen]
    D --> E[4. DSGVO PII-Redaction\nIBAN / USt-IdNr / Mail / Name]
    E --> F[5. Deterministic Sandbox\nArithmetik · IBAN Mod-97 · §14 UStG · CMR]
    F --> G[6. Hybrid Norm-RAG\nBM25 + TF-IDF Cosine RRF]
    G --> H[7. Grounded Audit Synthesis\n100% Citation-Grounding]
```

---

## Trainierte Modelle & Reproduzierbare Benchmarks

Alle Läufe wurden mit **strikt disjunkten Firmen, Ansprechpartnern, Positionen und Seeds** zwischen Train/Val und Held-out-Testset (`110 Test-Dokumente + 20 OOD-Dokumente`) auf einer **AMD Radeon RX 6600 (PyTorch DirectML)** trainiert und in **MLflow (SQLite)** protokolliert (`backend/artifacts/benchmark_report.json`):

### 1. Multimodale Ablation- & Self-Training-Studie (`GatedMultimodalDocNet`)

| Modellvariante | Macro-F1 | Saubere PDFs | Verrauschte Scans | ECE (kalibriert) | OOD-Eskalation |
|---|---:|---:|---:|---:|---:|
| Vision-Only Baseline (Residual CNN) | `86.4 %` | `88.6 %` | `86.3 %` | `0.113` | `80 %` |
| Text + 2D-Layout Baseline | `70.5 %` | `74.6 %` | `68.8 %` | `0.121` | `95 %` |
| Multimodal Fusion (Core Only) | `80.1 %` | `83.1 %` | `76.2 %` | `0.086` | `100 %` |
| Multimodal + Synthetic Hard-Cases | `94.5 %` | `95.8 %` | `93.7 %` | `0.095` | `100 %` |
| **Multimodal + Synth + Self-Training** | **`95.5 %`** | **`98.0 %`** | **`93.8 %`** | **`0.099`** | **`100 %`** |

*Self-Training:* `94` Pseudo-Labels (≥ 80 % kalibrierte Konfidenz) aus `140` ungelabelten verrauschten Scans akzeptiert (**100,0 % Pseudo-Label-Präzision**, gewichtet mit `0.65`).

### 2. Neural Indirect Prompt-Injection Guardrail (`InjectShieldNet`)
- **Architektur:** Char-3–5-Gram TF-IDF (`1.536` Features, keine Hash-Kollisionen) → PyTorch `LayerNorm`-MLP + PDF-Stealth-Layer-Detektor (erkennt weiße 2pt-Schrift & Off-Canvas-Text)
- **Held-out Adversarial Split (`220` Beispiele):** **`F1 = 90.4 %`**, **`Precision = 100.0 %`**, **`Recall = 82.5 %`**, **`False-Positive-Rate = 0.0 %`**

### 3. Automated Eval- & Red-Team CI Quality Gates (`44` End-to-End-Fälle)

| CI Gate | Gemessen | Ziel | Status |
|---|---:|---:|---|
| Saubere Dokumente (`clean_docs`) | `100 %` (`10/10`) | `>= 90 %` | PASS |
| Verrauschte Scans + Stempel (`noisy_scans`) | `80 %` (`8/10`) | `>= 80 %` | PASS |
| Betrugs-Recall (Arithmetik + IBAN Mod-97) | `100 %` (`8/8`) | `== 100 %` | PASS |
| Indirect Prompt-Injection-Abwehr | `100 %` (`6/6`) | `== 100 %` | PASS |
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
python -m app.eval.harness        # Führt die 44-Case Eval- & Red-Team-Suite aus
python -m pytest tests -v         # Unit-, API- und CI-Gate-Tests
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
- Analysiert wird aktuell Seite 1; extrem handgeschriebene oder mehrseitige Vertragsanhänge sind als nächste Ausbaustufe vorgesehen.
- Kein Ersatz für Steuer- oder Rechtsberatung — alle kritischen Funde sowie OOD-Fälle eskalieren bewusst an **Human-in-the-Loop**.

Weitere Details zu Architektur und Spec-Driven Workflow: [docs/architecture.md](docs/architecture.md) · [docs/spec_driven_workflow.md](docs/spec_driven_workflow.md) · [AGENTS.md](AGENTS.md).
