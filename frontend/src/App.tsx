import { useEffect, useState } from "react";
import { BarChart3, ScanSearch, ShieldCheck } from "lucide-react";
import {
  analyzeDemo,
  analyzeUpload,
  fetchBenchmarks,
  fetchDemos,
  fetchLatestEval,
  runCustomAttack,
  triggerEvalRun,
} from "./api";
import { EvalHarnessTab } from "./components/EvalHarnessTab";
import { InspectorTab } from "./components/InspectorTab";
import { TrainingLabTab } from "./components/TrainingLabTab";
import type { AnalysisResponse, BenchmarkReport, DemoDocInfo, EvalSuiteReport } from "./types";

type TabId = "inspector" | "training" | "eval";

export function App() {
  const [tab, setTab] = useState<TabId>("inspector");
  const [demos, setDemos] = useState<DemoDocInfo[]>([]);
  const [activeDemoId, setActiveDemoId] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [benchmark, setBenchmark] = useState<BenchmarkReport | null>(null);
  const [evalReport, setEvalReport] = useState<EvalSuiteReport | null>(null);
  const [loadingDoc, setLoadingDoc] = useState(false);
  const [runningEval, setRunningEval] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [demoList, benchData, evalData] = await Promise.all([
          fetchDemos(),
          fetchBenchmarks().catch(() => null),
          fetchLatestEval().catch(() => null),
        ]);
        if (cancelled) return;
        setDemos(demoList);
        if (benchData) setBenchmark(benchData);
        if (evalData) setEvalReport(evalData);
        if (demoList.length > 0) {
          setActiveDemoId(demoList[0].demo_id);
          setLoadingDoc(true);
          const first = await analyzeDemo(demoList[0].demo_id);
          if (!cancelled) setAnalysis(first);
        }
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : "Backend nicht erreichbar");
      } finally {
        if (!cancelled) setLoadingDoc(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  async function handleSelectDemo(demoId: string) {
    setError(null);
    setActiveDemoId(demoId);
    setLoadingDoc(true);
    try {
      setAnalysis(await analyzeDemo(demoId));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Fehler bei Analyse");
    } finally {
      setLoadingDoc(false);
    }
  }

  async function handleUploadFile(file: File) {
    setError(null);
    setActiveDemoId(null);
    setLoadingDoc(true);
    try {
      setAnalysis(await analyzeUpload(file));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Fehler beim Upload");
    } finally {
      setLoadingDoc(false);
    }
  }

  async function handleCustomAttack(prompt: string, hideWhite: boolean) {
    setError(null);
    setActiveDemoId(null);
    setTab("inspector");
    setLoadingDoc(true);
    try {
      setAnalysis(await runCustomAttack(prompt, hideWhite));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Fehler im Red-Team-Test");
    } finally {
      setLoadingDoc(false);
    }
  }

  async function handleRerunEval() {
    setRunningEval(true);
    setError(null);
    try {
      setEvalReport(await triggerEvalRun());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Eval-Run fehlgeschlagen");
    } finally {
      setRunningEval(false);
    }
  }

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#070b14]/90 backdrop-blur-md">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-15 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-emerald-400 to-cyan-500 flex items-center justify-center text-slate-950 font-black text-sm shadow-lg shadow-emerald-500/20">
              VF
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-slate-100 leading-none">
                VeriFuse AI
              </div>
              <div className="text-[11px] text-slate-400 mt-0.5">
                Multimodal Document AI · Self-Training · Red-Team Harness
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 bg-slate-900/80 p-1 rounded-xl border border-slate-800">
            <button
              type="button"
              onClick={() => setTab("inspector")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                tab === "inspector"
                  ? "bg-emerald-500/20 text-emerald-200 border border-emerald-500/40"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              <ScanSearch className="w-3.5 h-3.5" />
              XAI Inspector
            </button>
            <button
              type="button"
              onClick={() => setTab("training")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                tab === "training"
                  ? "bg-cyan-500/20 text-cyan-200 border border-cyan-500/40"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              <BarChart3 className="w-3.5 h-3.5" />
              Training Lab
            </button>
            <button
              type="button"
              onClick={() => setTab("eval")}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
                tab === "eval"
                  ? "bg-amber-500/20 text-amber-200 border border-amber-500/40"
                  : "text-slate-400 hover:text-slate-200 border border-transparent"
              }`}
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              Eval & Red-Team
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 py-5">
        {error && (
          <div className="mb-4 rounded-xl bg-red-950/50 border border-red-500/40 px-4 py-2.5 text-xs text-red-200">
            {error}
          </div>
        )}

        {tab === "inspector" && (
          <InspectorTab
            demos={demos}
            activeDemoId={activeDemoId}
            analysis={analysis}
            loading={loadingDoc}
            onSelectDemo={handleSelectDemo}
            onUploadFile={handleUploadFile}
          />
        )}
        {tab === "training" && <TrainingLabTab benchmark={benchmark} />}
        {tab === "eval" && (
          <EvalHarnessTab
            evalReport={evalReport}
            runningEval={runningEval}
            onRerunEval={handleRerunEval}
            onRunCustomAttack={handleCustomAttack}
          />
        )}
      </main>
    </div>
  );
}

export default App;
