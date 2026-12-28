# Spec-Driven Workflow & Harness

1. **Contract ([AGENTS.md](../AGENTS.md)):** Verbietet LLM-Arithmetik, erzwingt `0 %` PII-Leakage, `100 %` Citation-Grounding und disjunkte Train/Test-Entitäten.
2. **Sandbox ([sandbox.py](../backend/app/agent/sandbox.py)):** Isolierte deterministische Fachprüfungen außerhalb generativer Komponenten.
3. **60-Case CI-Harness ([harness.py](../backend/app/eval/harness.py)):** `9` harte Quality & Security Gates bei jedem Push (`Clean ≥ 90 %`, `Noisy ≥ 80 %`, `Fraud 100 %`, `Sandbox-Edge 100 %`, `Gate-Adaption 100 %`, `Injection 100 %`, `PII-Leak 0 %`, `Grounding 100 %`, `OOD 100 %`).
4. **Nightly Red-Team ([k8s/verifuse-k8s.yaml](../k8s/verifuse-k8s.yaml)):** Wiederkehrender Kubernetes-`CronJob` gegen das Produktions-Image.
