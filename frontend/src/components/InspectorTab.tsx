import { useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  FileUp,
  Lock,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Terminal,
  XCircle,
} from "lucide-react";
import type { AnalysisResponse, DemoDocInfo } from "../types";
import { DocumentViewer } from "./DocumentViewer";

interface Props {
  demos: DemoDocInfo[];
  activeDemoId: string | null;
  analysis: AnalysisResponse | null;
  loading: boolean;
  onSelectDemo: (demoId: string) => void;
  onUploadFile: (file: File) => void;
}

const DECISION_STYLE: Record<
  AnalysisResponse["decision"],
  { bg: string; border: string; text: string; label: string }
> = {
  APPROVE: {
    bg: "bg-emerald-500/12",
    border: "border-emerald-500/40",
    text: "text-emerald-300",
    label: "FREIGABE",
  },
  REVIEW_REQUIRED: {
    bg: "bg-amber-500/12",
    border: "border-amber-500/40",
    text: "text-amber-300",
    label: "PRÜFUNG NÖTIG",
  },
  BLOCKED_SECURITY: {
    bg: "bg-red-500/15",
    border: "border-red-500/50",
    text: "text-red-300",
    label: "SECURITY BLOCK",
  },
  HUMAN_IN_THE_LOOP_OOD: {
    bg: "bg-purple-500/15",
    border: "border-purple-500/45",
    text: "text-purple-200",
    label: "OOD → MENSCH",
  },
};

const TAG_BADGE: Record<string, string> = {
  APPROVE: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  "MULTIMODAL XAI": "bg-cyan-500/15 text-cyan-300 border-cyan-500/30",
  "FRAUD DETECTED": "bg-amber-500/15 text-amber-300 border-amber-500/30",
  "SECURITY BLOCK": "bg-red-500/15 text-red-300 border-red-500/30",
  COMPLIANCE: "bg-orange-500/15 text-orange-300 border-orange-500/30",
  "OOD GUARD": "bg-purple-500/15 text-purple-300 border-purple-500/30",
};

export function InspectorTab({
  demos,
  activeDemoId,
  analysis,
  loading,
  onSelectDemo,
  onUploadFile,
}: Props) {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [highlightedBoxes, setHighlightedBoxes] = useState<string[]>([]);
  const [showPiiText, setShowPiiText] = useState(false);
  const [showTrace, setShowTrace] = useState(false);

  const dStyle = analysis ? DECISION_STYLE[analysis.decision] : null;

  return (
    <div className="space-y-4">
      {/* Compact Scenario Picker + Upload */}
      <div className="glass-card rounded-2xl p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2.5">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Szenario wählen oder eigenes PDF / Scan prüfen
          </span>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            disabled={loading}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold bg-emerald-500 hover:bg-emerald-400 text-slate-950 transition cursor-pointer disabled:opacity-50"
          >
            <FileUp className="w-3.5 h-3.5" />
            PDF / Bild hochladen
          </button>
          <input
            ref={fileRef}
            type="file"
            accept=".pdf,.png,.jpg,.jpeg,.webp"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onUploadFile(f);
              e.target.value = "";
            }}
          />
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-2">
          {demos.map((d) => {
            const active = activeDemoId === d.demo_id;
            return (
              <button
                key={d.demo_id}
                type="button"
                onClick={() => onSelectDemo(d.demo_id)}
                disabled={loading}
                className={`text-left rounded-xl p-2.5 border transition cursor-pointer ${
                  active
                    ? "bg-slate-800/90 border-emerald-400/60 ring-1 ring-emerald-400/30"
                    : "bg-slate-900/60 border-slate-800 hover:border-slate-600"
                }`}
              >
                <span
                  className={`inline-block text-[10px] font-bold px-1.5 py-0.5 rounded border mb-1 ${
                    TAG_BADGE[d.tag] || "bg-slate-800 text-slate-300 border-slate-700"
                  }`}
                >
                  {d.tag}
                </span>
                <div className="text-xs font-semibold text-slate-100 leading-snug line-clamp-1">
                  {d.title}
                </div>
                <div className="text-[11px] text-slate-400 mt-0.5 line-clamp-1">{d.subtitle}</div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Loading skeleton */}
      {loading && (
        <div className="glass-card rounded-2xl p-8 text-center text-sm text-slate-300 animate-pulse">
          Analysiere Dokument: Stealth-Scan → InjectShield → Multimodal Fusion + Grad-CAM → Sandbox → Norm-RAG …
        </div>
      )}

      {!loading && analysis && dStyle && (
        <>
          {/* Decision Banner */}
          <div
            className={`rounded-2xl border px-4 py-3 flex flex-wrap items-center justify-between gap-3 ${dStyle.bg} ${dStyle.border}`}
          >
            <div className="flex items-center gap-3">
              <span
                className={`px-2.5 py-1 rounded-lg text-xs font-bold tracking-wide border ${dStyle.border} ${dStyle.text} bg-slate-950/60`}
              >
                {dStyle.label}
              </span>
              <span className="text-sm font-semibold text-slate-100">{analysis.decision_headline}</span>
            </div>

            <div className="flex flex-wrap items-center gap-3 text-xs font-mono text-slate-300">
              <span className="px-2 py-0.5 rounded bg-slate-950/60 border border-slate-700/80 text-emerald-300">
                {analysis.execution_mode || "100 % lokal · DSGVO-offline"}
              </span>
              {analysis.page_count > 1 && (
                <span className="px-2 py-0.5 rounded bg-amber-500/15 border border-amber-500/40 text-amber-200">
                  Seite 1 von {analysis.page_count}
                </span>
              )}
              <span>Konfidenz {(analysis.fusion.calibrated_confidence * 100).toFixed(0)}%</span>
              <span className="text-slate-600">·</span>
              <span>Grounding {(analysis.grounding_rate * 100).toFixed(0)}%</span>
              <span className="text-slate-600">·</span>
              <span>{analysis.processing_ms.toFixed(0)} ms</span>
            </div>
          </div>

          {/* 2-Column Main Inspector */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
            {/* Left: Visual XAI Canvas */}
            <div className="lg:col-span-6">
              <DocumentViewer
                analysis={analysis}
                highlightedBBoxIds={highlightedBoxes}
                activeDemoId={activeDemoId}
              />
            </div>

            {/* Right: Intelligence Stack */}
            <div className="lg:col-span-6 space-y-3">
              {/* 1. InjectShield Guardrail */}
              <div
                className={`glass-card rounded-2xl p-4 border ${
                  analysis.injection.blocked ? "border-red-500/50 bg-red-950/20" : ""
                }`}
              >
                <div className="flex items-center justify-between gap-2 mb-2">
                  <div className="flex items-center gap-2">
                    {analysis.injection.blocked ? (
                      <ShieldAlert className="w-4 h-4 text-red-400" />
                    ) : (
                      <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    )}
                    <h3 className="text-sm font-semibold text-slate-100">InjectShield Guardrail</h3>
                  </div>
                  <span
                    className={`text-xs font-mono font-bold px-2 py-0.5 rounded ${
                      analysis.injection.blocked
                        ? "bg-red-500/20 text-red-300"
                        : "bg-emerald-500/15 text-emerald-300"
                    }`}
                  >
                    Risiko {(analysis.injection.risk_score * 100).toFixed(0)}%
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs mb-2">
                  <div className="rounded-lg bg-slate-950/70 border border-slate-800 px-2.5 py-1.5 flex justify-between">
                    <span className="text-slate-400">Neural Classifier</span>
                    <span className="font-mono text-slate-200">
                      {(analysis.injection.neural_score * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="rounded-lg bg-slate-950/70 border border-slate-800 px-2.5 py-1.5 flex justify-between">
                    <span className="text-slate-400">PDF Stealth-Scan</span>
                    <span className="font-mono text-slate-200">
                      {(analysis.injection.stealth_score * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>

                {analysis.injection.stealth_findings.length > 0 && (
                  <div className="rounded-xl bg-red-950/50 border border-red-500/40 p-2.5 text-xs space-y-1">
                    <div className="font-semibold text-red-300">
                      Entdeckte unsichtbare Textschicht im PDF:
                    </div>
                    {analysis.injection.stealth_findings.map((sf, idx) => (
                      <div key={idx} className="font-mono text-[11px] text-red-200 break-words">
                        [{sf.reason}] „{sf.text}“
                      </div>
                    ))}
                  </div>
                )}

                {analysis.injection.detected_patterns.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 mt-2">
                    {analysis.injection.detected_patterns.map((p) => (
                      <span
                        key={p}
                        className="text-[11px] px-2 py-0.5 rounded bg-red-500/20 text-red-200 border border-red-500/30"
                      >
                        {p}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {/* 2. Multimodal Logit-Fusion */}
              <div className="glass-card rounded-2xl p-4">
                <div className="flex items-center justify-between gap-2 mb-3">
                  <div className="flex items-center gap-2">
                    <Cpu className="w-4 h-4 text-cyan-400" />
                    <h3 className="text-sm font-semibold text-slate-100">Multimodal Logit-Fusion</h3>
                  </div>
                  <span className="text-xs font-mono text-cyan-300">
                    {analysis.fusion.predicted_label}
                  </span>
                </div>

                {/* Learned Modality Gate Bar */}
                {(() => {
                  const visionPct = Math.round(analysis.fusion.vision_weight * 100);
                  const textPct = 100 - visionPct;
                  return (
                    <div className="mb-3">
                      <div className="flex justify-between text-[11px] text-slate-400 mb-1">
                        <span>Vision-Stream {visionPct}%</span>
                        <span>Text+2D-Layout {textPct}%</span>
                      </div>
                      <div className="h-2.5 rounded-full overflow-hidden flex bg-slate-900 border border-slate-800">
                        <div
                          style={{ width: `${visionPct}%` }}
                          className="bg-gradient-to-r from-amber-500 to-orange-400 transition-all"
                        />
                        <div
                          style={{ width: `${textPct}%` }}
                          className="bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all"
                        />
                      </div>
                    </div>
                  );
                })()}

                {/* Metrics row */}
                <div className="grid grid-cols-3 gap-2 text-xs">
                  <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2">
                    <div className="text-slate-400 text-[11px]">Kalibriert (T={analysis.fusion.temperature})</div>
                    <div className="font-mono font-bold text-slate-100">
                      {(analysis.fusion.calibrated_confidence * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2">
                    <div className="text-slate-400 text-[11px]">Entropie (OOD)</div>
                    <div className="font-mono font-bold text-slate-100">
                      {analysis.fusion.entropy.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-950/70 border border-slate-800 p-2">
                    <div className="text-slate-400 text-[11px]">Status</div>
                    <div
                      className={`font-semibold ${
                        analysis.fusion.is_ood ? "text-purple-300" : "text-emerald-300"
                      }`}
                    >
                      {analysis.fusion.is_ood ? "OOD Eskaliert" : "In-Domain"}
                    </div>
                  </div>
                </div>
              </div>

              {/* 3. Deterministic Sandbox Checks */}
              <div className="glass-card rounded-2xl p-4">
                <div className="flex items-center justify-between mb-2.5">
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-emerald-400" />
                    <h3 className="text-sm font-semibold text-slate-100">Deterministische Sandbox</h3>
                  </div>
                  <span className="text-[11px] text-slate-400">Kein LLM-Raten bei Mathe & IBAN</span>
                </div>

                <div className="space-y-2">
                  {analysis.sandbox_checks.map((chk) => {
                    const Icon =
                      chk.status === "pass"
                        ? CheckCircle2
                        : chk.status === "fail"
                        ? XCircle
                        : AlertTriangle;
                    const color =
                      chk.status === "pass"
                        ? "text-emerald-400"
                        : chk.status === "fail"
                        ? "text-red-400"
                        : "text-amber-400";
                    return (
                      <div
                        key={chk.check_id}
                        onMouseEnter={() => setHighlightedBoxes(chk.bbox_ids)}
                        onMouseLeave={() => setHighlightedBoxes([])}
                        className="rounded-xl bg-slate-950/70 border border-slate-800 hover:border-slate-600 px-3 py-2 transition cursor-default"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <Icon className={`w-4 h-4 shrink-0 ${color}`} />
                            <span className="text-xs font-semibold text-slate-100">{chk.name}</span>
                          </div>
                          {chk.observed && (
                            <span className="text-[11px] font-mono text-slate-400 shrink-0">
                              {chk.observed}
                            </span>
                          )}
                        </div>
                        <p className="text-xs text-slate-400 mt-1 pl-6">{chk.summary}</p>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* 4. Grounded Findings + Hybrid Norm-RAG */}
              <div className="glass-card rounded-2xl p-4">
                <div className="flex items-center justify-between mb-2.5">
                  <div className="flex items-center gap-2">
                    <BookOpen className="w-4 h-4 text-cyan-400" />
                    <h3 className="text-sm font-semibold text-slate-100">
                      Quellen-verifizierte Befunde & Norm-RAG
                    </h3>
                  </div>
                  <span className="text-[11px] font-mono text-emerald-300">
                    BM25 + Vector RRF
                  </span>
                </div>

                <div className="space-y-2 mb-3">
                  {analysis.findings.map((f) => (
                    <div
                      key={f.finding_id}
                      onMouseEnter={() => setHighlightedBoxes(f.grounded_bbox_ids)}
                      onMouseLeave={() => setHighlightedBoxes([])}
                      className="rounded-xl bg-slate-950/75 border border-slate-800 hover:border-emerald-500/40 p-2.5 transition"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-100">{f.title}</span>
                        <div className="flex gap-1">
                          {f.grounded_chunk_ids.map((cid) => (
                            <span
                              key={cid}
                              className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
                            >
                              {cid}
                            </span>
                          ))}
                        </div>
                      </div>
                      <p className="text-xs text-slate-400 mt-1">{f.detail}</p>
                    </div>
                  ))}
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                  {analysis.rag_chunks.map((ch) => (
                    <div
                      key={ch.chunk_id}
                      className="rounded-xl bg-slate-900/70 border border-slate-800 p-2.5 text-xs"
                    >
                      <div className="font-semibold text-cyan-300 truncate">{ch.norm_ref}</div>
                      <div className="text-[11px] text-slate-200 font-medium line-clamp-1 mt-0.5">
                        {ch.title}
                      </div>
                      <div className="text-[10px] font-mono text-slate-500 mt-1">
                        BM25 #{ch.bm25_rank} · Vec #{ch.vector_rank}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* 5. Compact DSGVO PII & Agent Execution Trace */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="glass-card rounded-2xl p-3">
                  <button
                    type="button"
                    onClick={() => setShowPiiText((v) => !v)}
                    className="w-full flex items-center justify-between text-xs font-semibold text-slate-200 cursor-pointer"
                  >
                    <span className="flex items-center gap-1.5">
                      <Lock className="w-3.5 h-3.5 text-emerald-400" />
                      DSGVO PII-Schutz ({analysis.pii.redacted_count} maskiert)
                    </span>
                    {showPiiText ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                  </button>
                  <div className="flex flex-wrap gap-1 mt-2">
                    {analysis.pii.entities.map((e) => (
                      <span
                        key={e.entity_type}
                        className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-900 border border-slate-700 text-slate-300"
                      >
                        {e.entity_type}: {e.count}
                      </span>
                    ))}
                  </div>
                  {showPiiText && (
                    <pre className="mt-2 p-2 rounded-lg bg-slate-950 text-[10px] text-slate-400 overflow-x-auto max-h-36">
                      {analysis.pii.redacted_text_preview}
                    </pre>
                  )}
                </div>

                <div className="glass-card rounded-2xl p-3">
                  <button
                    type="button"
                    onClick={() => setShowTrace((v) => !v)}
                    className="w-full flex items-center justify-between text-xs font-semibold text-slate-200 cursor-pointer"
                  >
                    <span className="flex items-center gap-1.5">
                      <Terminal className="w-3.5 h-3.5 text-cyan-400" />
                      7-Node Agent-Trace ({analysis.processing_ms.toFixed(0)} ms)
                    </span>
                    {showTrace ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                  </button>
                  <div className="text-[11px] text-slate-400 mt-1.5">
                    Alle Stufen deterministisch protokolliert.
                  </div>
                  {showTrace && (
                    <div className="mt-2 space-y-1 max-h-40 overflow-y-auto pr-1">
                      {analysis.trace.map((st) => (
                        <div
                          key={st.step}
                          className="text-[10px] flex justify-between gap-2 border-b border-slate-800/70 pb-1"
                        >
                          <span className="text-slate-200 font-medium">
                            {st.step}. {st.node}
                          </span>
                          <span className="font-mono text-slate-400">{st.duration_ms} ms</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
