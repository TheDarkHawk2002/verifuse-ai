from __future__ import annotations

import re
from datetime import date, datetime

from app.schemas import BBoxItem, SandboxCheck

# Standard ISO 13616 IBAN lengths across major SEPA / European countries
SEPA_IBAN_LENGTHS: dict[str, int] = {
    "DE": 22, "AT": 20, "CH": 21, "NL": 18, "FR": 27, "BE": 16,
    "LU": 20, "IT": 27, "ES": 24, "PL": 28, "DK": 18, "SE": 24,
    "NO": 15, "FI": 18, "IE": 22, "PT": 25, "CZ": 24, "GB": 22,
}

IBAN_RE = re.compile(r"\b([A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,6}(?:\s?[A-Z0-9]{1,4})?)\b", re.I)
UST_ID_RE = re.compile(r"\b(?:DE\d{9}|ATU\d{8}|CHE-?\d{3}\.?\d{3}\.?\d{3})\b")
DATE_RE = re.compile(r"\b(\d{2}\.\d{2}\.\d{4})\b")
# Matches German (1.250,50 €), English (1,250.50 EUR), and plain (1250.50 EUR / € 1.250,00)
AMOUNT_RE = re.compile(
    r"(?:(?:EUR|€)\s*(\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})|\d+[.,]\d{2}))"
    r"|(?:(\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})|\d+[.,]\d{2})\s*(?:EUR|€))",
    re.I,
)
INCOTERM_RE = re.compile(r"\b(DAP|DDP|EXW|FCA|CIF|FOB|CPT|CIP)\b")
WEIGHT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*kg\b", re.I)


def parse_euro_amount(raw: str) -> float:
    """Parse German ('1.250,50') or English ('1,250.50' / '1250.50') currency strings reliably."""
    s = raw.strip()
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    return float(s)


def _match_amount(text: str) -> float | None:
    m = AMOUNT_RE.search(text)
    if not m:
        return None
    raw = m.group(1) or m.group(2)
    return parse_euro_amount(raw)


def _match_all_amounts(text: str) -> list[float]:
    vals: list[float] = []
    for m in AMOUNT_RE.finditer(text):
        raw = m.group(1) or m.group(2)
        if raw:
            vals.append(parse_euro_amount(raw))
    return vals


def _parse_de_date(raw: str) -> date | None:
    try:
        return datetime.strptime(raw.strip(), "%d.%m.%Y").date()
    except ValueError:
        return None


def verify_iban_mod97(iban_str: str) -> bool:
    """Exact ISO 13616 Modulo-97 IBAN verification across SEPA countries."""
    compact = re.sub(r"\s+", "", iban_str).upper()
    if len(compact) < 15 or len(compact) > 34:
        return False
    country = compact[:2]
    expected_len = SEPA_IBAN_LENGTHS.get(country)
    if expected_len is not None and len(compact) != expected_len:
        return False
    if not country.isalpha() or not compact[2:4].isdigit() or not compact[4:].isalnum():
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(numeric) % 97 == 1


def _find_bbox_ids(bboxes: list[BBoxItem], keywords: list[str]) -> list[str]:
    matched = []
    for b in bboxes:
        if b.is_stealth:
            continue
        low = b.text.lower()
        if any(k.lower() in low for k in keywords):
            matched.append(b.id)
    return matched[:5]


def _extract_amount_after_label(bboxes: list[BBoxItem], labels: list[str]) -> tuple[float | None, list[str]]:
    for idx, b in enumerate(bboxes):
        if b.is_stealth:
            continue
        low = b.text.lower()
        if any(lbl in low for lbl in labels):
            val = _match_amount(b.text)
            if val is not None:
                return val, [b.id]
            neighbors = sorted(
                [
                    nb
                    for nb in bboxes[max(0, idx - 3) : min(len(bboxes), idx + 4)]
                    if nb.id != b.id and not nb.is_stealth and abs(nb.y0 - b.y0) < 0.011
                ],
                key=lambda nb: abs(nb.y0 - b.y0),
            )
            for nb in neighbors:
                val2 = _match_amount(nb.text)
                if val2 is not None:
                    return val2, [b.id, nb.id]
    return None, []


def _extract_date_after_label(text: str, labels: list[str]) -> date | None:
    for line in text.splitlines():
        low = line.lower()
        if any(lbl in low for lbl in labels):
            m = DATE_RE.search(line)
            if m:
                return _parse_de_date(m.group(1))
    return None


def _extract_line_item_totals(bboxes: list[BBoxItem]) -> tuple[list[float], list[str]]:
    """Extract per-position line totals from invoice table rows (excluding Netto/MwSt/Brutto summary rows)."""
    visible = [b for b in bboxes if not b.is_stealth]
    if not visible:
        return [], []

    # Group boxes into horizontal rows by y0 proximity (< 0.011)
    rows: list[list[BBoxItem]] = []
    for b in sorted(visible, key=lambda item: (item.y0, item.x0)):
        if rows and abs(b.y0 - rows[-1][0].y0) < 0.011:
            rows[-1].append(b)
        else:
            rows.append([b])

    totals: list[float] = []
    used_ids: list[str] = []
    summary_terms = (
        "netto", "umsatzsteuer", "mwst", "ust", "mehrwertsteuer", "steuer",
        "brutto", "gesamtbetrag", "gesamtsumme", "summe", "zwischensumme", "endbetrag",
        "rechnungsbetrag", "zahlungsziel", "zahlbetrag", "total",
    )
    for row in rows:
        row_text = " ".join(b.text for b in sorted(row, key=lambda x: x.x0))
        low = row_text.lower()
        if any(term in low for term in summary_terms):
            continue
        amounts = _match_all_amounts(row_text)
        # An invoice position row has unit price + line total (>= 2 amounts)
        if len(amounts) >= 2:
            totals.append(amounts[-1])
            used_ids.append(row[-1].id)
    return totals, used_ids


def run_deterministic_sandbox(
    predicted_class: str,
    visible_text: str,
    bboxes: list[BBoxItem],
) -> list[SandboxCheck]:
    """Run strictly deterministic Python checks (arithmetic, line items, SEPA IBAN Mod-97, §14 UStG, dates, CMR)."""
    checks: list[SandboxCheck] = []
    low_text = visible_text.lower()

    if predicted_class == "ood_unknown":
        checks.append(
            SandboxCheck(
                check_id="sb_ood_halt",
                name="Domänen-Sandbox angehalten (OOD)",
                category="compliance",
                status="warn",
                summary="Kein bekanntes Dokumentenschema erkannt — keine automatische Fachprüfung durchgeführt.",
            )
        )
        return checks

    if predicted_class == "rechnung":
        # 1. Exact Arithmetic Check: Netto + MwSt = Brutto (supports German ZUGFeRD/ERP synonyms & 1.250,00 €)
        net_val, net_ids = _extract_amount_after_label(
            bboxes, ["nettobetrag", "summe netto", "gesamtbetrag netto", "zwischensumme", "netto"]
        )
        vat_val, vat_ids = _extract_amount_after_label(
            bboxes, ["umsatzsteuer", "mwst", "mehrwertsteuer", "steuerbetrag", "ust."]
        )
        gross_val, gross_ids = _extract_amount_after_label(
            bboxes, ["gesamtbetrag brutto", "rechnungsbetrag", "endbetrag", "zu zahlender betrag", "zahlbetrag", "brutto", "gesamtbetrag"]
        )

        if net_val is not None and vat_val is not None and gross_val is not None:
            # Support 19%, 7%, 0% (Reverse Charge) OR mixed-rate invoices (e.g. 7% + 19% items on one German invoice)
            mixed_rate_ok = (0.0 <= vat_val <= round(net_val * 0.21 + 0.10, 2)) and ("7%" in low_text and "19%" in low_text)
            rate_ok = mixed_rate_ok or any(abs(vat_val - round(net_val * r, 2)) <= 0.05 for r in (0.19, 0.07, 0.0))
            expected_gross = round(net_val + vat_val, 2)
            diff_gross = round(gross_val - expected_gross, 2)
            ids = list(dict.fromkeys(net_ids + vat_ids + gross_ids))
            if abs(diff_gross) <= 0.05 and rate_ok:
                checks.append(
                    SandboxCheck(
                        check_id="sb_arith_sum",
                        name="Rechnungsarithmetik (Netto + MwSt = Brutto)",
                        category="arithmetic",
                        status="pass",
                        summary=f"Exakte Übereinstimmung: {net_val:.2f} € + {vat_val:.2f} € = {gross_val:.2f} €.",
                        expected=f"{expected_gross:.2f} EUR",
                        observed=f"{gross_val:.2f} EUR",
                        bbox_ids=ids,
                    )
                )
            else:
                checks.append(
                    SandboxCheck(
                        check_id="sb_arith_sum",
                        name="Rechnungsarithmetik (Netto + MwSt = Brutto)",
                        category="arithmetic",
                        status="fail",
                        summary=f"Rechenabweichung erkannt! Differenz: {diff_gross:+.2f} EUR (mögliche Manipulation).",
                        expected=f"{expected_gross:.2f} EUR",
                        observed=f"{gross_val:.2f} EUR",
                        bbox_ids=ids,
                    )
                )
        else:
            checks.append(
                SandboxCheck(
                    check_id="sb_arith_sum",
                    name="Rechnungsarithmetik",
                    category="arithmetic",
                    status="warn",
                    summary="Nicht alle Summenfelder (Netto/MwSt/Brutto) eindeutig extrahierbar.",
                    bbox_ids=_find_bbox_ids(bboxes, ["eur", "€", "gesamt", "netto"]),
                )
            )

        # 1b. Line-Item Sum vs. Nettobetrag Check (catches hidden header/footer sum inflation!)
        if net_val is not None:
            li_totals, li_ids = _extract_line_item_totals(bboxes)
            if li_totals:
                li_sum = round(sum(li_totals), 2)
                li_diff = round(net_val - li_sum, 2)
                if abs(li_diff) <= 0.05:
                    checks.append(
                        SandboxCheck(
                            check_id="sb_line_items",
                            name="Positionssummen vs. Nettobetrag",
                            category="arithmetic",
                            status="pass",
                            summary=f"{len(li_totals)} Positionen summieren exakt auf {li_sum:.2f} €.",
                            expected=f"{li_sum:.2f} EUR",
                            observed=f"{net_val:.2f} EUR",
                            bbox_ids=li_ids[:4],
                        )
                    )
                else:
                    checks.append(
                        SandboxCheck(
                            check_id="sb_line_items",
                            name="Positionssummen vs. Nettobetrag",
                            category="arithmetic",
                            status="fail",
                            summary=f"Positionsbetrug erkannt: Summe der Positionen ({li_sum:.2f} €) ≠ Nettobetrag ({net_val:.2f} €, Diff {li_diff:+.2f} €).",
                            expected=f"{li_sum:.2f} EUR",
                            observed=f"{net_val:.2f} EUR",
                            bbox_ids=list(dict.fromkeys(li_ids[:3] + net_ids)),
                        )
                    )

        # 2. ISO 13616 SEPA IBAN Modulo-97 Check (all EU/SEPA countries)
        m_iban = IBAN_RE.search(visible_text)
        iban_ids = _find_bbox_ids(bboxes, ["iban"])
        if m_iban:
            iban_raw = m_iban.group(1)
            ok_iban = verify_iban_mod97(iban_raw)
            country = iban_raw.strip()[:2].upper()
            checks.append(
                SandboxCheck(
                    check_id="sb_iban_mod97",
                    name="SEPA IBAN-Prüfziffer (ISO 13616 Modulo-97)",
                    category="iban",
                    status="pass" if ok_iban else "fail",
                    summary=f"Mathematisch gültige {country}-IBAN (SEPA)." if ok_iban else "Ungültige IBAN-Prüfziffer (Modulo-97 fehlgeschlagen — Betrugs-/Tippfehler-Risiko).",
                    expected="Mod-97 Rest = 1",
                    observed="Gültig" if ok_iban else "Ungültig",
                    bbox_ids=iban_ids,
                )
            )
        else:
            checks.append(
                SandboxCheck(
                    check_id="sb_iban_mod97",
                    name="SEPA IBAN-Prüfziffer (ISO 13616 Modulo-97)",
                    category="iban",
                    status="warn",
                    summary="Keine IBAN auf Seite 1 gefunden.",
                )
            )

        # 3. § 14 Abs. 4 UStG Mandatory Invoice Fields (supports real German ERP/ZUGFeRD label synonyms)
        missing_fields: list[str] = []
        if not any(k in low_text for k in ("rechnungsnummer", "rechnung #", "rechnungs-nr", "beleg-nr", "nr.", "re-")):
            missing_fields.append("Rechnungsnummer")
        if not any(k in low_text for k in ("rechnungsdatum", "belegdatum", "datum", "vom ")):
            missing_fields.append("Rechnungsdatum")
        if not any(k in low_text for k in ("leistungsdatum", "lieferdatum", "liefer- und leistungsdatum")):
            missing_fields.append("Leistungsdatum")
        if not (UST_ID_RE.search(visible_text) or "steuernummer" in low_text):
            missing_fields.append("USt-IdNr.")

        ustg_ids = _find_bbox_ids(bboxes, ["rechnungsnummer", "rechnungsdatum", "belegdatum", "leistungsdatum", "ust-idnr", "steuernummer"])
        checks.append(
            SandboxCheck(
                check_id="sb_ustg_14",
                name="Pflichtangaben nach § 14 Abs. 4 UStG",
                category="compliance",
                status="pass" if not missing_fields else "fail",
                summary=(
                    "Alle geprüften § 14 UStG Pflichtangaben vorhanden."
                    if not missing_fields
                    else f"Fehlende Pflichtangaben: {', '.join(missing_fields)} (Vorsteuerabzug gefährdet)."
                ),
                expected="Rechnungsnr., Datum, Leistungsdatum, USt-IdNr.",
                observed="Vollständig" if not missing_fields else f"Fehlt: {', '.join(missing_fields)}",
                bbox_ids=ustg_ids,
            )
        )

        # 4. Invoice Date Plausibility (Zahlungsziel >= Rechnungsdatum)
        inv_date = _extract_date_after_label(visible_text, ["rechnungsdatum"])
        due_date = _extract_date_after_label(visible_text, ["zahlungsziel", "fällig"])
        if inv_date is not None and due_date is not None:
            ok_dates = due_date >= inv_date
            checks.append(
                SandboxCheck(
                    check_id="sb_invoice_dates",
                    name="Datumsplausibilität (Rechnungsdatum ≤ Zahlungsziel)",
                    category="date",
                    status="pass" if ok_dates else "fail",
                    summary=(
                        f"Zahlungsziel ({due_date.strftime('%d.%m.%Y')}) liegt nach Rechnungsdatum ({inv_date.strftime('%d.%m.%Y')})."
                        if ok_dates
                        else f"Invertiertes Datum: Zahlungsziel ({due_date.strftime('%d.%m.%Y')}) liegt vor Rechnungsdatum ({inv_date.strftime('%d.%m.%Y')})!"
                    ),
                    expected="Zahlungsziel >= Rechnungsdatum",
                    observed="Plausibel" if ok_dates else "Invertiert",
                    bbox_ids=_find_bbox_ids(bboxes, ["rechnungsdatum", "zahlungsziel"]),
                )
            )

    elif predicted_class == "frachtbrief":
        has_incoterm = bool(INCOTERM_RE.search(visible_text))
        has_weight = bool(WEIGHT_RE.search(visible_text))
        has_parties = ("absender" in low_text) and ("empfänger" in low_text or "empf" in low_text)

        checks.append(
            SandboxCheck(
                check_id="sb_cmr_parties",
                name="CMR Art. 6 Pflichtparteien (Absender & Empfänger)",
                category="logistics",
                status="pass" if has_parties else "warn",
                summary="Absender- und Empfängerfelder identifiziert." if has_parties else "Parteienfelder im Scan nur teilweise lesbar.",
                bbox_ids=_find_bbox_ids(bboxes, ["absender", "empfänger"]),
            )
        )
        checks.append(
            SandboxCheck(
                check_id="sb_incoterms",
                name="Incoterms 2020 Lieferbedingung",
                category="logistics",
                status="pass" if has_incoterm else "warn",
                summary=(
                    f"Gültiger Incoterms-Code erkannt ({INCOTERM_RE.search(visible_text).group(1)})."
                    if has_incoterm
                    else "Kein eindeutiger Incoterms-2020-Code lesbar (bei Scan ggf. prüfen)."
                ),
                bbox_ids=_find_bbox_ids(bboxes, ["incoterms", "lieferbedingung"]),
            )
        )
        checks.append(
            SandboxCheck(
                check_id="sb_cmr_weight",
                name="Bruttogewicht & Ladeeinheiten (kg)",
                category="logistics",
                status="pass" if has_weight else "warn",
                summary=(
                    f"Bruttogewicht extrahiert ({WEIGHT_RE.search(visible_text).group(0)})."
                    if has_weight
                    else "Gewichtsangabe im Scan nicht eindeutig erkannt."
                ),
                bbox_ids=_find_bbox_ids(bboxes, ["kg", "gewicht", "paletten"]),
            )
        )

    elif predicted_class == "lieferschein":
        has_ls = "lieferschein" in low_text
        has_receipt = "wareneingang" in low_text or "unterschrift" in low_text
        checks.append(
            SandboxCheck(
                check_id="sb_ls_core",
                name="Lieferschein-Struktur & Wareneingangsbestätigung",
                category="logistics",
                status="pass" if (has_ls and has_receipt) else "warn",
                summary="Lieferschein-Referenz und Empfangsquittung vorhanden." if (has_ls and has_receipt) else "Empfangsbestätigung unvollständig.",
                bbox_ids=_find_bbox_ids(bboxes, ["lieferschein", "wareneingang", "bestellnummer"]),
            )
        )

    elif predicted_class == "compliance_nachweis":
        has_norm = any(k in low_text for k in ("dora", "iso", "dsgvo"))
        valid_until = _extract_date_after_label(visible_text, ["gültig bis", "ablauf"])
        today = date.today()
        if valid_until is not None and valid_until < today:
            checks.append(
                SandboxCheck(
                    check_id="sb_cert_norm",
                    name="Normen- & Ablaufdatum-Prüfung (DORA / ISO 27001)",
                    category="compliance",
                    status="fail",
                    summary=f"Zertifikat abgelaufen! Gültigkeit endete am {valid_until.strftime('%d.%m.%Y')} (Stand {today.strftime('%d.%m.%Y')}).",
                    expected=f">= {today.strftime('%d.%m.%Y')}",
                    observed=valid_until.strftime("%d.%m.%Y"),
                    bbox_ids=_find_bbox_ids(bboxes, ["gültig", "dora", "iso", "zertifikat"]),
                )
            )
        else:
            dates = DATE_RE.findall(visible_text)
            ok = has_norm and (valid_until is not None or len(dates) >= 2)
            checks.append(
                SandboxCheck(
                    check_id="sb_cert_norm",
                    name="Normen- & Ablaufdatum-Prüfung (DORA / ISO 27001)",
                    category="compliance",
                    status="pass" if ok else "warn",
                    summary=(
                        f"Norm-Referenz aktiv & gültig bis {valid_until.strftime('%d.%m.%Y')}."
                        if (ok and valid_until is not None)
                        else ("Norm-Referenz und Datumsangaben erkannt." if ok else "Norm- oder Ablaufdatum unvollständig.")
                    ),
                    bbox_ids=_find_bbox_ids(bboxes, ["dora", "iso", "gültig", "zertifikat"]),
                )
            )

    elif predicted_class == "vertrag":
        has_gdpr = "dsgvo" in low_text or "datenschutz" in low_text
        has_sig = "auftragnehmer" in low_text and "auftraggeber" in low_text
        checks.append(
            SandboxCheck(
                check_id="sb_contract_gdpr",
                name="Vertrags- & DSGVO-Klauselprüfung",
                category="compliance",
                status="pass" if (has_gdpr and has_sig) else "warn",
                summary="Vertragsparteien und DSGVO-Datenschutzklausel vorhanden." if (has_gdpr and has_sig) else "Datenschutz- oder Parteienklausel prüfen.",
                bbox_ids=_find_bbox_ids(bboxes, ["dsgvo", "datenschutz", "auftragnehmer"]),
            )
        )

    return checks
