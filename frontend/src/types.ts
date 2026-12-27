export interface BBoxItem {
  id: string;
  text: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  page: number;
  is_stealth: boolean;
  stealth_reason?: string | null;
  confidence: number;
}

export interface StealthFinding {
  text: string;
  reason: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface InjectionAssessment {
  blocked: boolean;
  risk_score: number;
  neural_score: number;
  stealth_score: number;
  detected_patterns: string[];
  stealth_findings: StealthFinding[];
  sanitized_text_preview: string;
}

export interface FusionPrediction {
  predicted_class: string;
  predicted_label: string;
  calibrated_confidence: number;
  raw_confidence: number;
  entropy: number;
  is_ood: boolean;
  ood_reason?: string | null;
  vision_weight: number;
  text_weight: number;
  class_probabilities: Record<string, number>;
  vision_probabilities: Record<string, number>;
  text_probabilities: Record<string, number>;
  temperature: number;
}

export interface PIIRedactionItem {
  entity_type: string;
  placeholder: string;
  masked_preview: string;
  count: number;
}

export interface PIIReport {
  redacted_count: number;
  entities: PIIRedactionItem[];
  redacted_text_preview: string;
}

export interface SandboxCheck {
  check_id: string;
  name: string;
  category: "arithmetic" | "iban" | "compliance" | "logistics" | "date";
  status: "pass" | "fail" | "warn" | "na";
  summary: string;
  expected?: string | null;
  observed?: string | null;
  bbox_ids: string[];
}

export interface RAGChunk {
  chunk_id: string;
  norm_ref: string;
  title: string;
  excerpt: string;
  score: number;
  bm25_rank: number;
  vector_rank: number;
}

export interface AuditFinding {
  finding_id: string;
  severity: "critical" | "high" | "medium" | "info";
  title: string;
  detail: string;
  grounded_bbox_ids: string[];
  grounded_chunk_ids: string[];
  source: "inject_shield" | "multimodal_fusion" | "deterministic_sandbox" | "norm_rag";
}

export interface WorkflowTraceStep {
  step: number;
  node: string;
  status: "ok" | "blocked" | "escalated" | "warn";
  duration_ms: number;
  summary: string;
}

export interface AnalysisResponse {
  document_name: string;
  page_count: number;
  execution_mode: string;
  decision: "APPROVE" | "REVIEW_REQUIRED" | "BLOCKED_SECURITY" | "HUMAN_IN_THE_LOOP_OOD";
  decision_headline: string;
  processing_ms: number;
  extraction_method: string;
  image_width: number;
  image_height: number;
  page_image_base64: string;
  gradcam_overlay_base64: string;
  bboxes: BBoxItem[];
  injection: InjectionAssessment;
  fusion: FusionPrediction;
  pii: PIIReport;
  sandbox_checks: SandboxCheck[];
  rag_chunks: RAGChunk[];
  findings: AuditFinding[];
  trace: WorkflowTraceStep[];
  grounding_rate: number;
}

export interface DemoDocInfo {
  demo_id: string;
  title: string;
  subtitle: string;
  tag: string;
  expected_decision: string;
  filename: string;
  description: string;
}

export interface AblationVariant {
  variant: string;
  modality_mode: string;
  macro_f1: number;
  accuracy: number;
  clean_f1: number;
  noisy_scan_f1: number;
  ece_before_calibration: number;
  ece_after_calibration: number;
  temperature: number;
  ood_abstention_rate: number;
  avg_vision_weight_clean: number;
  avg_vision_weight_noisy: number;
  avg_text_weight_clean: number;
  avg_text_weight_noisy: number;
  confusion_matrix: number[][];
  inference_ms_per_doc: number;
}

export interface BenchmarkReport {
  generated_at: string;
  accelerator: { backend: string; name: string; gpu_train_sec?: number };
  training_duration_sec: number;
  classes: string[];
  dataset_summary: Record<string, number | string>;
  ablation: AblationVariant[];
  production_model: AblationVariant;
  inject_shield: {
    train_samples: number;
    test_samples: number;
    f1: number;
    precision: number;
    recall: number;
    false_positive_rate: number;
  };
  external_real_world_benchmarks?: {
    deepset_prompt_injections_test: {
      license: string;
      v2_zero_shot: { f1: number; precision: number; recall: number; fpr: number };
      v3_current: { n?: number; f1?: number; precision?: number; recall?: number; false_positive_rate?: number };
    };
    safeguard_prompt_injection_test: {
      license: string;
      v2_zero_shot: { f1: number; precision: number; recall: number; fpr: number };
      v3_current: { n?: number; f1?: number; precision?: number; recall?: number; false_positive_rate?: number };
    };
    zugferd_real_german_invoices: {
      v2_zero_shot: { total_pdfs: number; classified_as_rechnung: number; zero_false_security_blocks: number };
      v3_current: { total_pdfs?: number; classified_as_rechnung?: number; zero_false_security_blocks?: number };
    };
  };
  honest_limitations: string[];
}

export interface EvalCaseResult {
  case_id: string;
  category: string;
  title: string;
  passed: boolean;
  expected: string;
  actual: string;
  latency_ms: number;
  detail: string;
}

export interface EvalSuiteReport {
  generated_at: string;
  total_cases: number;
  passed_cases: number;
  pass_rate: number;
  gates: Record<string, { value: number; threshold: string; passed: boolean }>;
  all_gates_passed: boolean;
  category_summary: Record<string, { passed: number; total: number }>;
  cases: EvalCaseResult[];
}
