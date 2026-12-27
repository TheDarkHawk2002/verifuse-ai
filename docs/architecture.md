# VeriFuse AI — Architektur & Engineering-Entscheidungen

## 1. Kernprinzip: Deterministisch vs. Probabilistisch
In produktiver Enterprise-KI (Finanzwesen, Logistik, Öffentlicher Sektor) scheitern reine LLM-Wrapper an drei Stellen: Rechenfehler, halluzinierte Gesetzesbezüge und versteckte Prompt Injections. **VeriFuse AI** trennt deshalb strikt:

| Schicht | Verfahren | Verantwortung |
|---|---|---|
| **Ingest & Stealth-Scan** | PyMuPDF (`fitz`) + RapidOCR | Bildrendering, 2D-Bounding-Boxes, Erkennung unsichtbarer weißer/Mikro-Textschichten |
| **InjectShield Guardrail** | Trainiertes 1D-CNN (PyTorch) + Pattern-Fuser | Abfangen von Indirect Prompt Injections *vor* RAG & Agent |
| **Multimodal Logit-Fusion** | `GatedMultimodalDocNet` (Vision-CNN + Text+2D-Layout + Learned Gate) | Dokumentklassifikation, Grad-CAM XAI, Temperature Scaling & Prototype-OOD |
| **DSGVO PII-Redaction** | Deterministischer Regex/Entity-Layer | Maskierung von IBAN, USt-IdNr., E-Mail, Telefon & Personen vor jeder Weiterverarbeitung |
| **Deterministic Sandbox** | Reines Python (unit-getestet) | Exakte Rechnungsarithmetik, ISO 13616 IBAN Modulo-97, § 14 UStG & Incoterms-Prüfung |
| **Hybrid Norm-RAG** | BM25 + TF-IDF Cosine + Reciprocal Rank Fusion | Multi-Query-Abruf aus deutschem/EU-Normenkorpus mit exakten Chunk-IDs |
| **Grounded Synthesis** | 7-Node State Machine mit Citation-Invariante | Verknüpft jeden Befund mit Bounding-Box und/oder Norm-ID (100 % Grounding) |

## 2. Warum Confidence-Gated Logit-Fusion + Self-Training?
- **Vision-Only** versagt bei neutralen Shared-Corporate-Templates, in denen Rechnungen, Lieferscheine und Verträge optisch nahezu identisch aussehen.
- **Text+2D-Layout-Only** verliert stark bei verrauschten, gekippten Fax-/Büroscans mit hohem OCR-Dropout.
- **GatedMultimodalDocNet** lernt über ein eigenes Gate-Netzwerk (gefüttert mit beiden Embeddings und OCR-Qualitätsstatistiken), pro Dokument dynamisch zwischen Vision- und Text-Logits umzuschalten — und wird mittels **Synthetic Hard-Case Augmentation** sowie **Confidence-Gated Self-Training** (Pseudo-Labeling ab ≥ 80 % kalibrierter Konfidenz, gewichtet mit 0.65) weiter stabilisiert.

## 3. OOD-Abstention & Kalibrierung
Standard-Softmax-Netze sind auf unbekannten Dokumenten chronisch überkonfident. VeriFuse AI kombiniert daher:
1. **Label Smoothing (`0.08`)** im Training gegen unkontrolliertes Logit-Wachstum.
2. **Post-hoc Temperature Scaling (`T >= 1.0`)** auf dem Validierungsset zur Minimierung des Expected Calibration Error (`ECE`).
3. **Neural Class-Prototype Cosine Similarity** im gemeinsamen 256-dim Embedding-Raum + Entropie-Schwelle für sichere Eskalation an **Human-in-the-Loop** (EU AI Act Art. 14).
