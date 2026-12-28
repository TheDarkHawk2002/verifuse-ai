# Architektur — VeriFuse AI

## Prinzip: Deterministisch vs. Probabilistisch
| Schicht | Technik | Aufgabe |
|---|---|---|
| **Ingest & Stealth** | PyMuPDF + RapidOCR | 2D-Bounding-Boxes, Niedrigkontrast-/Mikrotext- & PDF-Metadaten-Scan |
| **InjectShield** | De-Obfuscation + Dual TF-IDF PyTorch MLP | Indirect Prompt Injections *vor* RAG/Agent blockieren |
| **Multimodal Fusion** | Vision-CNN + Text/2D-BBox + Learned Gate | Klassifikation, Grad-CAM XAI, Temperature Scaling & OOD-Prototypen |
| **PII-Redaction** | Deterministischer Regex/Entity-Layer | IBAN, USt-IdNr., E-Mail, Telefon & Personen nach DSGVO maskieren |
| **Sandbox** | Unit-getestetes Python | DE-Zahlen (`1.250,00 €`), Positionssummen, SEPA Mod-97, § 14 UStG, Ablaufdaten |
| **Hybrid Norm-RAG** | BM25 + TF-IDF Cosine (RRF) | Multi-Query-Abruf aus deutschem/EU-Normenkorpus mit Chunk-IDs |
| **Audit Synthesis** | 7-Node State Machine | 100 % Citation-Grounding (Bounding-Box oder Norm-ID) |

## ML-Design
- **Spatial BBox Dropout (`30 %`) + Komposita-5-Gramme:** Verhindert Layout-Overfitting auf synthetische Koordinaten und steigert Zero-Shot-Erkennung auf echten ZUGFeRD-PDFs (`1/12 → 9/12`).
- **Reliabilitäts-supervisiertes Gate:** Kein Bypass-Kollaps; schaltet adaptiv zwischen Vision (bei verrauschten Scans / fehlendem OCR) und Text (bei Shared-Templates).
- **OOD-Abstention:** Label Smoothing (`0.08`) + Temperature Scaling (`T ≥ 1.0`) + Neural Prototypes + Entropie-Guard → `100 %` Eskalation an Human-in-the-Loop.
