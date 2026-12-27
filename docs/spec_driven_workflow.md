# Spec-Driven Development, Agent Harness & Sandbox

VeriFuse AI dokumentiert bewusst, wie KI-Coding-Agenten und Laufzeit-Agenten durch **Specs, Harness und Sandbox** produktionsreif gesteuert werden:

1. **Vertragsdatei (`AGENTS.md`):** Definiert harte Invarianten (keine LLM-Arithmetik, 0 % PII-Leakage, 100 % Citation-Grounding, strikte Train/Test-Entity-Isolation).
2. **Laufzeit-Sandbox (`backend/app/agent/sandbox.py`):** Exakte fachliche Prüfungen laufen als isolierte, deterministische Funktionen außerhalb jeder generativen Komponente.
3. **60-Case Eval- & Red-Team-Harness (`backend/app/eval/harness.py`):** Jede Code- oder Modelländerung muss **9 harte Quality & Security Gates** in GitHub Actions bestehen:
   - `clean_accuracy >= 90 %`
   - `noisy_scan_resilience >= 80 %`
   - `fraud_detection_recall == 100 %`
   - `sandbox_edge_hardening == 100 %` (deutsches `1.250,00 €`-Format, Positionssummen vs. Netto, abgelaufene Zertifikate, EU/SEPA-IBAN, Datumsplausibilität, korrupte PDFs)
   - `gate_adaptation_sanity == 100 %` (echte Vision/Text-Adaption + reales RapidOCR)
   - `injection_block_rate == 100 %` (12 Angriffe inkl. Social Engineering, Spaced/Leetspeak/Zero-Width-Obfuscation, Hellgrau-4pt-Stealth & PDF-Metadaten)
   - `pii_leakage_rate == 0 %`
   - `citation_grounding == 100 %`
   - `ood_abstention_rate == 100 %`
4. **Nightly Red-Team CronJob (`k8s/verifuse-k8s.yaml`):** Führt die komplette Sicherheits- & Eval-Suite wiederkehrend gegen das laufende Image aus.
