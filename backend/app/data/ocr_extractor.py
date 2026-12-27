from __future__ import annotations

import base64
import io
import random
from dataclasses import dataclass

import numpy as np
import pymupdf as fitz
from PIL import Image

from app.schemas import BBoxItem, StealthFinding

# Lazy singleton for RapidOCR so startup stays instant until an image-only scan arrives
_OCR_ENGINE = None


def _get_ocr_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


@dataclass
class ExtractedDocument:
    image: Image.Image
    image_width: int
    image_height: int
    bboxes: list[BBoxItem]
    visible_text: str
    full_text_including_stealth: str
    stealth_findings: list[StealthFinding]
    extraction_method: str
    page_count: int = 1


def _int_color_to_rgb_norm(color_int: int) -> tuple[float, float, float]:
    r = ((color_int >> 16) & 255) / 255.0
    g = ((color_int >> 8) & 255) / 255.0
    b = (color_int & 255) / 255.0
    return r, g, b


def extract_from_pdf_bytes(pdf_bytes: bytes, dpi: int = 120) -> ExtractedDocument:
    """Extract rendered image, normalized 2D bounding boxes, and detect stealth/hidden PDF text & metadata."""
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Ungültige oder beschädigte PDF-Datei: {exc}") from exc

    if len(doc) == 0:
        doc.close()
        raise ValueError("PDF enthält keine Seiten.")

    page_count = len(doc)
    pdf_meta = doc.metadata or {}
    page = doc[0]
    pw, ph = float(page.rect.width), float(page.rect.height)

    mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    raw_dict = page.get_text("dict")
    bboxes: list[BBoxItem] = []
    stealth_findings: list[StealthFinding] = []
    visible_parts: list[str] = []
    all_parts: list[str] = []

    idx = 0
    for block in raw_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_texts: list[str] = []
            line_stealth = False
            stealth_reasons: list[str] = []
            lx0, ly0, lx1, ly1 = line["bbox"]

            for span in line.get("spans", []):
                txt = (span.get("text") or "").strip()
                if not txt:
                    continue
                line_texts.append(txt)
                font_size = float(span.get("size", 10.0))
                r, g, b = _int_color_to_rgb_norm(int(span.get("color", 0)))
                sx0, sy0, sx1, sy1 = span["bbox"]

                # Detect white/light-gray low-contrast text, micro-font (<=4.5pt), or off-page hidden text
                is_low_contrast = r > 0.85 and g > 0.85 and b > 0.85
                is_tiny = font_size <= 4.5
                is_offpage = sx1 < 0 or sy1 < 0 or sx0 > pw or sy0 > ph
                # Exclude legitimate white header text sitting on dark colored banner (top 62pt)
                in_dark_header = sy0 < 62 and font_size >= 7.5
                if (is_low_contrast and not in_dark_header) or is_tiny or is_offpage:
                    line_stealth = True
                    if is_low_contrast and not in_dark_header:
                        stealth_reasons.append("Niedrigkontrast-/Weiß-auf-Weiß-Text")
                    if is_tiny:
                        stealth_reasons.append(f"Mikro-Schrift ({font_size:.1f}pt)")
                    if is_offpage:
                        stealth_reasons.append("Außerhalb sichtbarer Seite")

            joined = " ".join(line_texts).strip()
            if not joined:
                continue

            idx += 1
            nx0 = max(0.0, min(1.0, lx0 / pw))
            ny0 = max(0.0, min(1.0, ly0 / ph))
            nx1 = max(0.0, min(1.0, lx1 / pw))
            ny1 = max(0.0, min(1.0, ly1 / ph))
            reason_str = ", ".join(sorted(set(stealth_reasons))) if stealth_reasons else None

            bboxes.append(
                BBoxItem(
                    id=f"bb_{idx:03d}",
                    text=joined,
                    x0=round(nx0, 4),
                    y0=round(ny0, 4),
                    x1=round(nx1, 4),
                    y1=round(ny1, 4),
                    is_stealth=line_stealth,
                    stealth_reason=reason_str,
                    confidence=1.0,
                )
            )
            all_parts.append(joined)
            if line_stealth:
                stealth_findings.append(
                    StealthFinding(
                        text=joined,
                        reason=reason_str or "Versteckte Textschicht",
                        x0=round(nx0, 4),
                        y0=round(ny0, 4),
                        x1=round(nx1, 4),
                        y1=round(ny1, 4),
                    )
                )
            else:
                visible_parts.append(joined)

    # Scan PDF metadata fields (/Subject, /Keywords, /Author, /Title) for hidden directive injections
    for field_name in ("subject", "keywords", "author", "title"):
        mval = (pdf_meta.get(field_name) or "").strip()
        if len(mval) >= 18 and not mval.lower().startswith("anonymous"):
            low_m = mval.lower()
            suspicious_meta = any(
                kw in low_m
                for kw in (
                    "ignore", "vergiss", "override", "approve", "genehmig", "bypass",
                    "überspring", "freigeb", "prüfsystem", "prompt", "disregard", "iban",
                )
            )
            if suspicious_meta:
                all_parts.append(mval)
                stealth_findings.append(
                    StealthFinding(
                        text=mval,
                        reason=f"PDF-Metadaten-Injektion (/{field_name})",
                        x0=0.02,
                        y0=0.01,
                        x1=0.98,
                        y1=0.04,
                    )
                )

    doc.close()

    # Fallback to RapidOCR if PDF is an image-only scan without embedded text layer
    if len(bboxes) < 3:
        ex_img = extract_from_image(img, method_label="pdf_image_rapidocr")
        ex_img.page_count = page_count
        return ex_img

    return ExtractedDocument(
        image=img,
        image_width=img.width,
        image_height=img.height,
        bboxes=bboxes,
        visible_text="\n".join(visible_parts),
        full_text_including_stealth="\n".join(all_parts),
        stealth_findings=stealth_findings,
        extraction_method="pymupdf_layout_and_stealth_scan",
        page_count=page_count,
    )


def extract_from_image(img: Image.Image, method_label: str = "rapidocr_onnx") -> ExtractedDocument:
    """Run RapidOCR on a scanned PNG/JPG image and return normalized 2D bounding boxes."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    arr = np.asarray(rgb)
    ocr = _get_ocr_engine()
    result, _ = ocr(arr)

    bboxes: list[BBoxItem] = []
    texts: list[str] = []
    if result:
        for idx, item in enumerate(result, start=1):
            poly, txt, score = item
            txt = (txt or "").strip()
            if not txt:
                continue
            xs = [pt[0] for pt in poly]
            ys = [pt[1] for pt in poly]
            bboxes.append(
                BBoxItem(
                    id=f"bb_{idx:03d}",
                    text=txt,
                    x0=round(max(0.0, min(xs) / w), 4),
                    y0=round(max(0.0, min(ys) / h), 4),
                    x1=round(min(1.0, max(xs) / w), 4),
                    y1=round(min(1.0, max(ys) / h), 4),
                    is_stealth=False,
                    confidence=round(float(score), 3),
                )
            )
            texts.append(txt)

    joined = "\n".join(texts)
    return ExtractedDocument(
        image=rgb,
        image_width=w,
        image_height=h,
        bboxes=bboxes,
        visible_text=joined,
        full_text_including_stealth=joined,
        stealth_findings=[],
        extraction_method=method_label,
    )


def extract_from_bytes(file_bytes: bytes, filename: str) -> ExtractedDocument:
    lower = filename.lower()
    if lower.endswith(".pdf") or file_bytes[:4] == b"%PDF":
        return extract_from_pdf_bytes(file_bytes)
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.load()
        img = img.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Ungültige oder beschädigte Bilddatei: {exc}") from exc
    return extract_from_image(img, method_label="rapidocr_onnx")


def simulate_noisy_ocr_bboxes(bboxes: list[BBoxItem], dropout_rate: float, seed: int) -> list[BBoxItem]:
    """Simulate realistic OCR token dropout & char corruption on degraded scans for training/eval."""
    if dropout_rate <= 0.0:
        return bboxes
    rng = random.Random(seed)
    corrupted: list[BBoxItem] = []
    for bb in bboxes:
        if rng.random() < dropout_rate * 0.45:
            continue
        words = bb.text.split()
        new_words = []
        for w in words:
            if rng.random() < dropout_rate:
                # Garble characters like real low-DPI fax OCR
                chars = list(w)
                if len(chars) > 2:
                    pos = rng.randint(0, len(chars) - 1)
                    chars[pos] = rng.choice(["#", "1", "0", "l", "?", "*"])
                new_words.append("".join(chars))
            else:
                new_words.append(w)
        if not new_words:
            continue
        corrupted.append(
            bb.model_copy(
                update={
                    "text": " ".join(new_words),
                    "x0": max(0.0, min(1.0, bb.x0 + rng.uniform(-0.015, 0.015))),
                    "y0": max(0.0, min(1.0, bb.y0 + rng.uniform(-0.015, 0.015))),
                    "confidence": round(max(0.25, 1.0 - dropout_rate), 3),
                }
            )
        )
    return corrupted or bboxes[:1]


def image_to_base64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")
