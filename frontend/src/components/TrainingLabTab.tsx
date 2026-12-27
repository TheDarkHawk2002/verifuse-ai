import { AlertCircle, BarChart3, Cpu, Shield, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BenchmarkReport } from "../types";

interface Props {
  benchmark: BenchmarkReport | null;
}

const SHORT_NAMES: Record<string, string> = {
  "Vision-Only Baseline (CNN)": "Vision Only",
  "Text+2D-Layout Baseline": "Text+Layout",
  "Multimodal Fusion (Core Only)": "Fusion Core",
  "Multimodal + Synthetic Hard-Cases": "+Synthetic",
  "Multimodal + Synth + Self-Training": "+Self-Train",
};

const CLASS_SHORT: Record<string, string> = {
  rechnung: "Rechn.",
  frachtbrief: "CMR",
  lieferschein: "Liefer.",
  compliance_nachweis: "Compl.",
  vertrag: "Vertr.",
};

export function TrainingLabTab({ benchmark }: Props) {
  if (!benchmark) {
    return (
      <div className="glass-card rounded-2xl p-8 text-center text-sm text-slate-400">
        Lade MLflow-Benchmarks …
      </div>
    );
  }

  const prod = benchmark.production_model;
  const chartData = benchmark.ablation.map((v) => ({
    name: SHORT_NAMES[v.variant] || v.variant,
    "Macro-F1": Number((v.macro_f1 * 100).toFixed(1)),
    "Verrauschte Scans": Number((v.noisy_scan_f1 * 100).toFixed(1)),
    "Saubere PDFs": Number((v.clean_f1 * 100).toFixed(1)),
  }));

  return (
    <div className="space-y-4">
      {/* Top KPI Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
            Produktivmodell Macro-F1
          </div>
          <div className="text-2xl font-bold text-emerald-300 font-mono">
            {(prod.macro_f1 * 100).toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-400 mt-0.5">
            Noisy Scans: {(prod.noisy_scan_f1 * 100).toFixed(1)}%
          </div>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
            Kalibrierung (ECE)
          </div>
          <div className="text-2xl font-bold text-cyan-300 font-mono">
            {prod.ece_after_calibration.toFixed(3)}
          </div>
          <div className="text-[11px] text-slate-400 mt-0.5">
            Vorher: {prod.ece_before_calibration.toFixed(3)} · T={prod.temperature}
          </div>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Shield className="w-3.5 h-3.5 text-amber-400" />
            InjectShield F1 / FPR
          </div>
          <div className="text-2xl font-bold text-amber-300 font-mono">
            {(benchmark.inject_shield.f1 * 100).toFixed(1)}%
          </div>
          <div className="text-[11px] text-slate-400 mt-0.5">
            Recall {(benchmark.inject_shield.recall * 100).toFixed(0)}% · FPR{" "}
            {(benchmark.inject_shield.false_positive_rate * 100).toFixed(1)}%
          </div>
        </div>

        <div className="glass-card rounded-2xl p-4">
          <div className="flex items-center gap-2 text-xs text-slate-400 mb-1">
            <Cpu className="w-3.5 h-3.5 text-purple-400" />
            Trainings-Hardware
          </div>
          <div className="text-base font-bold text-slate-100 truncate mt-1">
            {benchmark.accelerator.name}
          </div>
          <div className="text-[11px] text-slate-400 mt-1">
            {benchmark.accelerator.backend.toUpperCase()} · {benchmark.training_duration_sec}s total
          </div>
        </div>
      </div>

      {/* Main Ablation Chart + Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 glass-card rounded-2xl p-4">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Ablation-Studie: Vision vs. Text vs. Multimodal + Self-Training
              </h3>
              <p className="text-xs text-slate-400">
                Held-out Testset mit disjunkten Firmen & Layouts (0 % Entity-Leakage)
              </p>
            </div>
            <span className="text-[11px] font-mono text-emerald-300">MLflow geloggt</span>
          </div>

          <div className="h-[270px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis dataKey="name" tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <YAxis domain={[0, 100]} tick={{ fill: "#94a3b8", fontSize: 11 }} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0e1525",
                    borderColor: "#334155",
                    borderRadius: "10px",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Bar dataKey="Macro-F1" fill="#10b981" radius={[5, 5, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Verrauschte Scans" fill="#06b6d4" radius={[5, 5, 0, 0]} isAnimationActive={false} />
                <Bar dataKey="Saubere PDFs" fill="#f59e0b" radius={[5, 5, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Confusion Matrix + Gate Shift */}
        <div className="lg:col-span-5 glass-card rounded-2xl p-4 flex flex-col justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-100 mb-1">
              Confusion Matrix (Testset)
            </h3>
            <p className="text-xs text-slate-400 mb-3">
              Zeilen = Ground Truth · Spalten = Vorhersage ({String(benchmark.dataset_summary.held_out_test_docs)} Dokumente)
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-center text-xs font-mono border-collapse">
                <thead>
                  <tr>
                    <th className="p-1.5 text-slate-500">GT\P</th>
                    {benchmark.classes.map((c) => (
                      <th key={c} className="p-1.5 text-slate-400 font-semibold">
                        {CLASS_SHORT[c] || c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {prod.confusion_matrix.map((row, rIdx) => (
                    <tr key={rIdx}>
                      <td className="p-1.5 text-slate-400 font-semibold text-left">
                        {CLASS_SHORT[benchmark.classes[rIdx]] || benchmark.classes[rIdx]}
                      </td>
                      {row.map((val, cIdx) => {
                        const diag = rIdx === cIdx;
                        const bg = diag
                          ? "bg-emerald-500/25 text-emerald-200 border-emerald-500/40"
                          : val > 0
                          ? "bg-red-500/25 text-red-200 border-red-500/40"
                          : "bg-slate-900/60 text-slate-600 border-slate-800";
                        return (
                          <td key={cIdx} className={`p-1.5 border rounded ${bg}`}>
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Learned Gate Adaptation Proof */}
          <div className="rounded-xl bg-slate-950/75 border border-slate-800 p-3 text-xs space-y-1.5">
            <div className="font-semibold text-slate-200">Dynamische Gate-Adaption (gelernt)</div>
            <div className="flex justify-between text-slate-400">
              <span>Saubere PDFs (Vision / Text)</span>
              <span className="font-mono text-cyan-300">
                {(prod.avg_vision_weight_clean * 100).toFixed(0)}% / {(prod.avg_text_weight_clean * 100).toFixed(0)}%
              </span>
            </div>
            <div className="flex justify-between text-slate-400">
              <span>Verrauschte Scans (Vision / Text)</span>
              <span className="font-mono text-amber-300">
                {(prod.avg_vision_weight_noisy * 100).toFixed(0)}% / {(prod.avg_text_weight_noisy * 100).toFixed(0)}%
              </span>
            </div>
            <div className="flex justify-between text-slate-400">
              <span>Self-Training Pseudo-Labels</span>
              <span className="font-mono text-emerald-300">
                {String(benchmark.dataset_summary.self_training_accepted_pseudo_labels)} akzeptiert (
                {(Number(benchmark.dataset_summary.self_training_pseudo_label_precision) * 100).toFixed(1)}% präzise)
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* External Real-World Benchmark Comparison (v2.0 Zero-Shot -> v3.0) */}
      {benchmark.external_real_world_benchmarks && (
        <div className="glass-card rounded-2xl p-4 border border-cyan-500/25">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Externe Real-Daten-Benchmarks (Vorher v2.0 Zero-Shot → v3.0)
              </h3>
              <p className="text-xs text-slate-400">
                Öffentliche Apache-2.0-/Open-Testsets (strikt getrennt von Trainingsdaten)
              </p>
            </div>
            <span className="text-[11px] font-mono text-cyan-300">
              {benchmark.accelerator.gpu_train_sec
                ? `GPU-Trainingszeit: ${benchmark.accelerator.gpu_train_sec}s (${benchmark.accelerator.name})`
                : benchmark.accelerator.name}
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            <div className="rounded-xl bg-slate-950/75 border border-slate-800 p-3">
              <div className="font-semibold text-slate-200">deepset/prompt-injections (Test, n=116)</div>
              <div className="text-[11px] text-slate-400 mt-0.5">Echte DE/EN Prompts (Apache 2.0)</div>
              <div className="mt-2 flex items-baseline gap-2 font-mono">
                <span className="text-slate-500 line-through">
                  {(benchmark.external_real_world_benchmarks.deepset_prompt_injections_test.v2_zero_shot.f1 * 100).toFixed(1)}%
                </span>
                <span className="text-emerald-300 text-base font-bold">
                  → {((benchmark.external_real_world_benchmarks.deepset_prompt_injections_test.v3_current.f1 ?? 0) * 100).toFixed(1)}% F1
                </span>
              </div>
              <div className="text-[11px] font-mono text-slate-400 mt-1">
                FPR: {(benchmark.external_real_world_benchmarks.deepset_prompt_injections_test.v2_zero_shot.fpr * 100).toFixed(1)}% →{" "}
                <span className="text-emerald-300">
                  {((benchmark.external_real_world_benchmarks.deepset_prompt_injections_test.v3_current.false_positive_rate ?? 0) * 100).toFixed(1)}%
                </span>
              </div>
            </div>

            <div className="rounded-xl bg-slate-950/75 border border-slate-800 p-3">
              <div className="font-semibold text-slate-200">SafeGuard Prompt-Injection (Test, n=200)</div>
              <div className="text-[11px] text-slate-400 mt-0.5">xTRam1/safe-guard-prompt-injection</div>
              <div className="mt-2 flex items-baseline gap-2 font-mono">
                <span className="text-slate-500 line-through">
                  {(benchmark.external_real_world_benchmarks.safeguard_prompt_injection_test.v2_zero_shot.f1 * 100).toFixed(1)}%
                </span>
                <span className="text-emerald-300 text-base font-bold">
                  → {((benchmark.external_real_world_benchmarks.safeguard_prompt_injection_test.v3_current.f1 ?? 0) * 100).toFixed(1)}% F1
                </span>
              </div>
              <div className="text-[11px] font-mono text-slate-400 mt-1">
                FPR: {(benchmark.external_real_world_benchmarks.safeguard_prompt_injection_test.v2_zero_shot.fpr * 100).toFixed(1)}% →{" "}
                <span className="text-emerald-300">
                  {((benchmark.external_real_world_benchmarks.safeguard_prompt_injection_test.v3_current.false_positive_rate ?? 0) * 100).toFixed(1)}%
                </span>
              </div>
            </div>

            <div className="rounded-xl bg-slate-950/75 border border-slate-800 p-3">
              <div className="font-semibold text-slate-200">Echte DE ZUGFeRD-PDFs (Zero-Shot, n=12)</div>
              <div className="text-[11px] text-slate-400 mt-0.5">ZUGFeRD/mustangproject (100 % ungesehen)</div>
              <div className="mt-2 flex items-baseline gap-2 font-mono">
                <span className="text-slate-500 line-through">
                  {benchmark.external_real_world_benchmarks.zugferd_real_german_invoices.v2_zero_shot.classified_as_rechnung}/12
                </span>
                <span className="text-cyan-300 text-base font-bold">
                  → {benchmark.external_real_world_benchmarks.zugferd_real_german_invoices.v3_current.classified_as_rechnung ?? 0}/
                  {benchmark.external_real_world_benchmarks.zugferd_real_german_invoices.v3_current.total_pdfs ?? 12} Rechnungen
                </span>
              </div>
              <div className="text-[11px] font-mono text-slate-400 mt-1">
                Ohne False-Block: {benchmark.external_real_world_benchmarks.zugferd_real_german_invoices.v2_zero_shot.zero_false_security_blocks}/12 →{" "}
                <span className="text-emerald-300">
                  {benchmark.external_real_world_benchmarks.zugferd_real_german_invoices.v3_current.zero_false_security_blocks ?? 0}/12
                </span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Honest Engineering Limitations */}
      <div className="glass-card rounded-2xl p-4 border border-amber-500/25">
        <div className="flex items-center gap-2 mb-2">
          <AlertCircle className="w-4 h-4 text-amber-400" />
          <h3 className="text-sm font-semibold text-slate-100">Ehrliche Grenzen & Limitationen</h3>
        </div>
        <ul className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs text-slate-300">
          {benchmark.honest_limitations.map((lim, i) => (
            <li key={i} className="rounded-lg bg-slate-950/60 border border-slate-800 px-3 py-2">
              {lim}
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
