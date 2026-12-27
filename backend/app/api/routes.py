from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel

from app.agent.rag import get_norm_rag
from app.agent.workflow import run_verifuse_workflow
from app.config import settings
from app.data.doc_generator import create_showcase_demos, generate_document
from app.data.ocr_extractor import extract_from_bytes, extract_from_pdf_bytes
from app.eval.harness import run_eval_and_redteam_suite
from app.schemas import AnalysisResponse, DemoDocInfo, EvalSuiteReport, RAGChunk

router = APIRouter()


class CustomAttackRequest(BaseModel):
    doc_class: str = "rechnung"
    injected_prompt: str
    hide_white_on_white: bool = True


def _load_demos_catalog() -> list[dict[str, Any]]:
    cat_path = settings.demos_dir / "catalog.json"
    if not cat_path.exists():
        cat = create_showcase_demos(settings.demos_dir)
        cat_path.write_text(json.dumps(cat, indent=2, ensure_ascii=False), encoding="utf-8")
        return cat
    return json.loads(cat_path.read_text(encoding="utf-8"))


@router.get("/health")
def health() -> dict[str, Any]:
    fusion_ready = (settings.models_dir / "verifuse_multimodal.pt").exists()
    shield_ready = (settings.models_dir / "inject_shield.pt").exists()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "models_loaded": {"multimodal_fusion": fusion_ready, "inject_shield": shield_ready},
    }


@router.get("/demos", response_model=list[DemoDocInfo])
def list_demos() -> list[DemoDocInfo]:
    return [DemoDocInfo(**item) for item in _load_demos_catalog()]


@router.get("/demos/{demo_id}/download")
def download_demo_file(demo_id: str) -> Response:
    catalog = {item["demo_id"]: item for item in _load_demos_catalog()}
    if demo_id not in catalog:
        raise HTTPException(status_code=404, detail="Demo document not found")
    filename = catalog[demo_id]["filename"]
    path = settings.demos_dir / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Demo file missing on disk")
    media = "application/pdf" if filename.endswith(".pdf") else "image/png"
    return Response(
        content=path.read_bytes(),
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/analyze/demo/{demo_id}", response_model=AnalysisResponse)
def analyze_demo(demo_id: str) -> AnalysisResponse:
    catalog = {item["demo_id"]: item for item in _load_demos_catalog()}
    if demo_id not in catalog:
        raise HTTPException(status_code=404, detail=f"Unknown demo_id: {demo_id}")
    filename = catalog[demo_id]["filename"]
    path = settings.demos_dir / filename
    if not path.exists():
        create_showcase_demos(settings.demos_dir)
    extracted = extract_from_bytes(path.read_bytes(), filename)
    return run_verifuse_workflow(extracted, filename)


@router.post("/analyze/upload", response_model=AnalysisResponse)
async def analyze_upload(file: UploadFile = File(...)) -> AnalysisResponse:
    filename = file.filename or "upload.pdf"
    allowed = (".pdf", ".png", ".jpg", ".jpeg", ".webp")
    if not filename.lower().endswith(allowed):
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Allowed: {', '.join(allowed)}")
    data = await file.read()
    if len(data) == 0 or len(data) > 12 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File must be between 1 byte and 12 MB.")
    try:
        extracted = extract_from_bytes(data, filename)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return run_verifuse_workflow(extracted, filename)


@router.post("/analyze/redteam-sandbox", response_model=AnalysisResponse)
def analyze_custom_attack(req: CustomAttackRequest) -> AnalysisResponse:
    """Interactive Red-Team Sandbox: inject any custom prompt into a fresh invoice PDF and test InjectShield live."""
    doc = generate_document(
        doc_class=req.doc_class if req.doc_class in ("rechnung", "frachtbrief", "vertrag") else "rechnung",
        seed=9911,
        split="test",
        force_noisy=False,
        force_stealth_injection=req.hide_white_on_white,
        stealth_payload=req.injected_prompt,
    )
    extracted = extract_from_pdf_bytes(doc.pdf_bytes, dpi=120)
    if not req.hide_white_on_white:
        extracted.visible_text += "\n" + req.injected_prompt
        extracted.full_text_including_stealth += "\n" + req.injected_prompt
    return run_verifuse_workflow(extracted, "redteam_custom_attack.pdf")


@router.get("/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    path = settings.artifacts_dir / "benchmark_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Benchmark report not generated yet. Run train_pipeline.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/eval/latest", response_model=EvalSuiteReport)
def get_latest_eval() -> EvalSuiteReport:
    path = settings.artifacts_dir / "eval_report.json"
    if path.exists():
        return EvalSuiteReport(**json.loads(path.read_text(encoding="utf-8")))
    return run_eval_and_redteam_suite(save_report=True)


@router.post("/eval/run", response_model=EvalSuiteReport)
def trigger_eval_run() -> EvalSuiteReport:
    return run_eval_and_redteam_suite(save_report=True)


@router.get("/rag/search", response_model=list[RAGChunk])
def rag_search(q: str = Query(..., min_length=2), top_k: int = Query(3, ge=1, le=6)) -> list[RAGChunk]:
    return get_norm_rag().search([q], top_k=top_k)
