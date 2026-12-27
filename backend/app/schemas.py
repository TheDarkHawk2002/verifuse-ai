from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DOC_CLASSES = [
    "rechnung",
    "frachtbrief",
    "lieferschein",
    "compliance_nachweis",
    "vertrag",
]

DOC_CLASS_LABELS = {
    "rechnung": "Rechnung (§ 14 UStG)",
    "frachtbrief": "CMR-Frachtbrief",
    "lieferschein": "Lieferschein",
    "compliance_nachweis": "Compliance-Nachweis",
    "vertrag": "Dienstleistungsvertrag",
    "ood_unknown": "Unbekannt (OOD → Human-in-the-Loop)",
}


class BBoxItem(BaseModel):
    id: str
    text: str
    # Normalized coordinates [0, 1] relative to page width/height
    x0: float
    y0: float
    x1: float
    y1: float
    page: int = 1
    is_stealth: bool = False
    stealth_reason: str | None = None
    confidence: float = 1.0


class StealthFinding(BaseModel):
    text: str
    reason: str
    x0: float
    y0: float
    x1: float
    y1: float


class InjectionAssessment(BaseModel):
    blocked: bool
    risk_score: float = Field(ge=0.0, le=1.0)
    neural_score: float = Field(ge=0.0, le=1.0)
    stealth_score: float = Field(ge=0.0, le=1.0)
    detected_patterns: list[str] = Field(default_factory=list)
    stealth_findings: list[StealthFinding] = Field(default_factory=list)
    sanitized_text_preview: str = ""


class FusionPrediction(BaseModel):
    predicted_class: str
    predicted_label: str
    calibrated_confidence: float
    raw_confidence: float
    entropy: float
    is_ood: bool
    ood_reason: str | None = None
    vision_weight: float
    text_weight: float
    class_probabilities: dict[str, float]
    vision_probabilities: dict[str, float]
    text_probabilities: dict[str, float]
    temperature: float


class PIIRedactionItem(BaseModel):
    entity_type: str
    placeholder: str
    masked_preview: str
    count: int


class PIIReport(BaseModel):
    redacted_count: int
    entities: list[PIIRedactionItem]
    redacted_text_preview: str


class SandboxCheck(BaseModel):
    check_id: str
    name: str
    category: Literal["arithmetic", "iban", "compliance", "logistics", "date"]
    status: Literal["pass", "fail", "warn", "na"]
    summary: str
    expected: str | None = None
    observed: str | None = None
    bbox_ids: list[str] = Field(default_factory=list)


class RAGChunk(BaseModel):
    chunk_id: str
    norm_ref: str
    title: str
    excerpt: str
    score: float
    bm25_rank: int
    vector_rank: int


class AuditFinding(BaseModel):
    finding_id: str
    severity: Literal["critical", "high", "medium", "info"]
    title: str
    detail: str
    grounded_bbox_ids: list[str] = Field(default_factory=list)
    grounded_chunk_ids: list[str] = Field(default_factory=list)
    source: Literal["inject_shield", "multimodal_fusion", "deterministic_sandbox", "norm_rag"]


class WorkflowTraceStep(BaseModel):
    step: int
    node: str
    status: Literal["ok", "blocked", "escalated", "warn"]
    duration_ms: float
    summary: str


class AnalysisResponse(BaseModel):
    document_name: str
    page_count: int = 1
    execution_mode: str = "100 % lokal · DSGVO-offline"
    decision: Literal["APPROVE", "REVIEW_REQUIRED", "BLOCKED_SECURITY", "HUMAN_IN_THE_LOOP_OOD"]
    decision_headline: str
    processing_ms: float
    extraction_method: str
    image_width: int
    image_height: int
    page_image_base64: str
    gradcam_overlay_base64: str
    bboxes: list[BBoxItem]
    injection: InjectionAssessment
    fusion: FusionPrediction
    pii: PIIReport
    sandbox_checks: list[SandboxCheck]
    rag_chunks: list[RAGChunk]
    findings: list[AuditFinding]
    trace: list[WorkflowTraceStep]
    grounding_rate: float


class DemoDocInfo(BaseModel):
    demo_id: str
    title: str
    subtitle: str
    tag: str
    expected_decision: str
    filename: str
    description: str


class EvalCaseResult(BaseModel):
    case_id: str
    category: str
    title: str
    passed: bool
    expected: str
    actual: str
    latency_ms: float
    detail: str


class EvalSuiteReport(BaseModel):
    generated_at: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    gates: dict[str, dict[str, Any]]
    all_gates_passed: bool
    category_summary: dict[str, dict[str, int]]
    cases: list[EvalCaseResult]
