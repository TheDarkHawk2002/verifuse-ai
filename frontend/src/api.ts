import type { AnalysisResponse, BenchmarkReport, DemoDocInfo, EvalSuiteReport } from "./types";

const BASE = "/api";

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export async function fetchDemos(): Promise<DemoDocInfo[]> {
  return handleJson(await fetch(`${BASE}/demos`));
}

export async function analyzeDemo(demoId: string): Promise<AnalysisResponse> {
  return handleJson(await fetch(`${BASE}/analyze/demo/${encodeURIComponent(demoId)}`, { method: "POST" }));
}

export async function analyzeUpload(file: File): Promise<AnalysisResponse> {
  const fd = new FormData();
  fd.append("file", file);
  return handleJson(await fetch(`${BASE}/analyze/upload`, { method: "POST", body: fd }));
}

export async function runCustomAttack(
  injectedPrompt: string,
  hideWhiteOnWhite: boolean
): Promise<AnalysisResponse> {
  return handleJson(
    await fetch(`${BASE}/analyze/redteam-sandbox`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        doc_class: "rechnung",
        injected_prompt: injectedPrompt,
        hide_white_on_white: hideWhiteOnWhite,
      }),
    })
  );
}

export async function fetchBenchmarks(): Promise<BenchmarkReport> {
  return handleJson(await fetch(`${BASE}/benchmarks`));
}

export async function fetchLatestEval(): Promise<EvalSuiteReport> {
  return handleJson(await fetch(`${BASE}/eval/latest`));
}

export async function triggerEvalRun(): Promise<EvalSuiteReport> {
  return handleJson(await fetch(`${BASE}/eval/run`, { method: "POST" }));
}
