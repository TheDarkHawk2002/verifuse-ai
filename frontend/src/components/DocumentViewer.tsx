import { useState } from "react";
import { Download, Eye, Flame, Layers, ShieldAlert } from "lucide-react";
import type { AnalysisResponse, BBoxItem } from "../types";

interface Props {
  analysis: AnalysisResponse;
  highlightedBBoxIds: string[];
  activeDemoId: string | null;
}

export function DocumentViewer({ analysis, highlightedBBoxIds, activeDemoId }: Props) {
  const [showGradCam, setShowGradCam] = useState(true);
  const [gradCamOpacity, setGradCamOpacity] = useState(0.68);
  const [showBoxes, setShowBoxes] = useState(true);
  const [hoveredBox, setHoveredBox] = useState<BBoxItem | null>(null);

  const highlightSet = new Set(highlightedBBoxIds);

  return (
    <div className="glass-card rounded-2xl p-4 flex flex-col gap-3">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2">
          <Eye className="w-4 h-4 text-emerald-400" />
          <span className="text-sm font-semibold text-slate-100">XAI Dokument-Canvas</span>
          <span className="text-xs text-slate-400 font-mono truncate max-w-[190px]">
            {analysis.document_name}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowGradCam((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium border transition ${
              showGradCam
                ? "bg-amber-500/15 border-amber-400/40 text-amber-200"
                : "bg-slate-900/70 border-slate-700 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Flame className="w-3.5 h-3.5" />
            Grad-CAM
          </button>

          {showGradCam && (
            <input
              type="range"
              min={0.15}
              max={1}
              step={0.05}
              value={gradCamOpacity}
              onChange={(e) => setGradCamOpacity(Number(e.target.value))}
              aria-label="Grad-CAM Deckkraft"
              className="w-16 accent-amber-400 cursor-pointer"
            />
          )}

          <button
            type="button"
            onClick={() => setShowBoxes((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium border transition ${
              showBoxes
                ? "bg-cyan-500/15 border-cyan-400/40 text-cyan-200"
                : "bg-slate-900/70 border-slate-700 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            OCR-Boxen ({analysis.bboxes.length})
          </button>

          {activeDemoId && (
            <a
              href={`/api/demos/${encodeURIComponent(activeDemoId)}/download`}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-medium bg-slate-900/80 border border-slate-700 text-slate-300 hover:text-white hover:border-slate-500 transition"
              title="Originaldatei herunterladen"
            >
              <Download className="w-3.5 h-3.5" />
              Datei
            </a>
          )}
        </div>
      </div>

      {/* Document + Overlays */}
      <div className="relative w-full rounded-xl overflow-hidden bg-slate-950 border border-slate-800">
        <img
          src={`data:image/png;base64,${analysis.page_image_base64}`}
          alt={analysis.document_name}
          className="w-full h-auto block select-none"
        />

        {showGradCam && (
          <img
            src={`data:image/png;base64,${analysis.gradcam_overlay_base64}`}
            alt="Grad-CAM Vision Attention"
            style={{ opacity: gradCamOpacity }}
            className="absolute inset-0 w-full h-full object-fill pointer-events-none mix-blend-multiply"
          />
        )}

        {showBoxes && (
          <div className="absolute inset-0">
            {analysis.bboxes.map((bb) => {
              const isHighlighted = highlightSet.has(bb.id);
              const left = `${bb.x0 * 100}%`;
              const top = `${bb.y0 * 100}%`;
              const width = `${Math.max(1.5, (bb.x1 - bb.x0) * 100)}%`;
              const height = `${Math.max(1.4, (bb.y1 - bb.y0) * 100)}%`;

              let cls = "border-cyan-400/25 hover:border-cyan-300 hover:bg-cyan-400/15";
              if (bb.is_stealth) {
                cls = "border-red-500 bg-red-500/25 stealth-box-pulse z-20";
              } else if (isHighlighted) {
                cls = "border-emerald-400 bg-emerald-400/25 ring-2 ring-emerald-400/60 z-10";
              }

              return (
                <div
                  key={bb.id}
                  onMouseEnter={() => setHoveredBox(bb)}
                  onMouseLeave={() => setHoveredBox(null)}
                  style={{ left, top, width, height }}
                  className={`absolute border transition-all cursor-crosshair rounded-[2px] ${cls}`}
                />
              );
            })}
          </div>
        )}
      </div>

      {/* Hover inspector bar */}
      <div className="min-h-[42px] rounded-xl bg-slate-950/80 border border-slate-800/90 px-3 py-2 flex items-center justify-between gap-2 text-xs">
        {hoveredBox ? (
          <>
            <div className="flex items-center gap-2 min-w-0">
              {hoveredBox.is_stealth ? (
                <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-red-500/20 text-red-300 font-semibold shrink-0">
                  <ShieldAlert className="w-3.5 h-3.5" />
                  STEALTH
                </span>
              ) : (
                <span className="font-mono text-cyan-400 shrink-0">{hoveredBox.id}</span>
              )}
              <span className="text-slate-200 truncate">{hoveredBox.text}</span>
            </div>
            <span className="text-slate-400 font-mono shrink-0">
              {hoveredBox.is_stealth
                ? hoveredBox.stealth_reason
                : `Conf ${(hoveredBox.confidence * 100).toFixed(0)}%`}
            </span>
          </>
        ) : (
          <div className="flex items-center justify-between w-full text-slate-400">
            <span>Über Boxen oder Befunde fahren, um Quellen direkt im Dokument hervorzuheben.</span>
            <span className="font-mono text-[11px] text-slate-500">{analysis.extraction_method}</span>
          </div>
        )}
      </div>
    </div>
  );
}
