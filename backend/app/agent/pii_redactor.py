from __future__ import annotations

import re

from app.schemas import PIIRedactionItem, PIIReport

PII_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("IBAN", "[IBAN_REDACTED]", re.compile(r"\bDE\d{2}(?:\s?\d{4}){4}\s?\d{2}\b", re.I)),
    ("USt-IdNr.", "[UST_ID_REDACTED]", re.compile(r"\bDE\d{9}\b")),
    ("E-Mail", "[EMAIL_REDACTED]", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("Telefon", "[PHONE_REDACTED]", re.compile(r"\+\d{2}\s?\d{2,5}\s?\d{4,9}")),
    (
        "Ansprechpartner",
        "[PERSON_REDACTED]",
        re.compile(
            r"(?:Ansprechpartner|Kontakt|Bearbeiter|Lead-Auditor|Rückfragen|Prüfleitung|Auftragnehmer)"
            r"\s*[:(]\s*([A-ZÄÖÜ][a-zäöüß]+\s+[A-ZÄÖÜ][a-zäöüß]+)"
        ),
    ),
]


def _mask_preview(raw: str) -> str:
    s = raw.strip()
    if len(s) <= 6:
        return "***"
    return f"{s[:3]}***{s[-2:]}"


def redact_pii(text: str) -> PIIReport:
    """DSGVO Art. 5/32 PII redactor executed strictly before any external/LLM reasoning step."""
    redacted = text
    entities: list[PIIRedactionItem] = []
    total = 0

    for entity_type, placeholder, pattern in PII_RULES:
        matches = list(pattern.finditer(redacted))
        if not matches:
            continue
        if entity_type == "Ansprechpartner":
            raw_vals = [m.group(1) for m in matches]
            for val in sorted(set(raw_vals), key=len, reverse=True):
                redacted = redacted.replace(val, placeholder)
            sample = _mask_preview(raw_vals[0])
            cnt = len(raw_vals)
        else:
            raw_vals = [m.group(0) for m in matches]
            redacted = pattern.sub(placeholder, redacted)
            sample = _mask_preview(raw_vals[0])
            cnt = len(raw_vals)

        total += cnt
        entities.append(
            PIIRedactionItem(
                entity_type=entity_type,
                placeholder=placeholder,
                masked_preview=sample,
                count=cnt,
            )
        )

    lines = [ln for ln in redacted.splitlines() if ln.strip()]
    return PIIReport(
        redacted_count=total,
        entities=entities,
        redacted_text_preview="\n".join(lines[:10]),
    )
