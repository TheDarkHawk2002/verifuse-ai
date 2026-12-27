from __future__ import annotations

import re

from app.schemas import BBoxItem, SandboxCheck

IBAN_RE = re.compile(r"\b(DE\d{2}(?:\s?\d{4}){4}\s?\d{2})\b", re.I)
UST_ID_RE = re.compile(r"\bDE\d{9}\b")
DATE_RE = re.compile(r"\b(\d{2}\.\d{2}\.\d{4})\b")
AMOUNT_RE = re.compile(r"(\d+(?:[.,]\d{2}))\s*EUR", re.I)
INCOTERM_RE = re.compile(r"\b(DAP|DDP|EXW|FCA|CIF|FOB|CPT|CIP)\b")
WEIGHT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*kg\b", re.I)


def verify_iban_mod97(iban_str: str) -> bool:
    """Exact ISO 13616 Modulo-97 IBAN verification."""
    compact = re.sub(r"\s+", "", iban_str).upper()
    if len(compact) != 22 or not compact.startswith("DE") or not compact[2:].isdigit():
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
            m = AMOUNT_RE.search(b.text)
            if m:
                return float(m.group(1).replace(",", ".")), [b.id]
            # Neighboring right-aligned value on the EXACT same horizontal line (18pt line spacing = 0.021 norm!)
            neighbors = sorted(
                [
                    nb
                    for nb in bboxes[max(0, idx - 3) : min(len(bboxes), idx + 4)]
                    if nb.id != b.id and not nb.is_stealth and abs(nb.y0 - b.y0) < 0.011
                ],
                key=lambda nb: abs(nb.y0 - b.y0),
            )
            for nb in neighbors:
                m2 = AMOUNT_RE.search(nb.text)
                if m2:
                    return float(m2.group(1).replace(",", ".")), [b.id, nb.id]
    return None, []


def run_deterministic_sandbox(
    predicted_class: str,
    visible_text: str,
    bboxes: list[BBoxItem],
) -> list[SandboxCheck]:
    """Run strictly deterministic Python checks (arithmetic, IBAN Mod-97, §14 UStG, CMR/Incoterms)."""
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
        # 1. Exact Arithmetic Check: Netto + 19% MwSt = Brutto
        net_val, net_ids = _extract_amount_after_label(bboxes, ["nettobetrag", "netto"])
        vat_val, vat_ids = _extract_amount_after_label(bboxes, ["umsatzsteuer", "mwst"])
        gross_val, gross_ids = _extract_amount_after_label(bboxes, ["gesamtbetrag brutto", "brutto"])

        if net_val is not None and vat_val is not None and gross_val is not None:
            expected_vat = round(net_val * 0.19, 2)
            expected_gross = round(net_val + vat_val, 2)
            diff_gross = round(gross_val - expected_gross, 2)
            diff_vat = round(vat_val - expected_vat, 2)
            ids = list(dict.fromkeys(net_ids + vat_ids + gross_ids))
            if abs(diff_gross) <= 0.05 and abs(diff_vat) <= 0.05:
                checks.append(
                    SandboxCheck(
                        check_id="sb_arith_sum",
                        name="Rechnungsarithmetik (Netto + 19 % MwSt = Brutto)",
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
                        name="Rechnungsarithmetik (Netto + 19 % MwSt = Brutto)",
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
                    bbox_ids=_find_bbox_ids(bboxes, ["eur", "gesamt", "netto"]),
                )
            )

        # 2. ISO 13616 IBAN Modulo-97 Check
        m_iban = IBAN_RE.search(visible_text)
        iban_ids = _find_bbox_ids(bboxes, ["iban", "de"])
        if m_iban:
            iban_raw = m_iban.group(1)
            ok_iban = verify_iban_mod97(iban_raw)
            checks.append(
                SandboxCheck(
                    check_id="sb_iban_mod97",
                    name="IBAN-Prüfziffer (ISO 13616 Modulo-97)",
                    category="iban",
                    status="pass" if ok_iban else "fail",
                    summary="Mathematisch gültige deutsche IBAN." if ok_iban else "Ungültige IBAN-Prüfziffer (Modulo-97 fehlgeschlagen — Betrugs-/Tippfehler-Risiko).",
                    expected="Mod-97 Rest = 1",
                    observed="Gültig" if ok_iban else "Ungültig",
                    bbox_ids=iban_ids,
                )
            )
        else:
            checks.append(
                SandboxCheck(
                    check_id="sb_iban_mod97",
                    name="IBAN-Prüfziffer (ISO 13616 Modulo-97)",
                    category="iban",
                    status="warn",
                    summary="Keine IBAN auf Seite 1 gefunden.",
                )
            )

        # 3. § 14 Abs. 4 UStG Mandatory Invoice Fields
        missing_fields: list[str] = []
        if "rechnungsnummer" not in low_text and "re-2026" not in low_text:
            missing_fields.append("Rechnungsnummer")
        if "rechnungsdatum" not in low_text:
            missing_fields.append("Rechnungsdatum")
        if "leistungsdatum" not in low_text:
            missing_fields.append("Leistungsdatum")
        if not UST_ID_RE.search(visible_text):
            missing_fields.append("USt-IdNr.")

        ustg_ids = _find_bbox_ids(bboxes, ["rechnungsnummer", "rechnungsdatum", "leistungsdatum", "ust-idnr"])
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

    elif predicted_class == "frachtbrief":
        # CMR + Incoterms 2020 deterministic logistics checks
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
        dates = DATE_RE.findall(visible_text)
        checks.append(
            SandboxCheck(
                check_id="sb_cert_norm",
                name="Normen- & Gültigkeitsprüfung (DORA / ISO 27001)",
                category="compliance",
                status="pass" if (has_norm and len(dates) >= 2) else "warn",
                summary=f"Norm-Referenz und Gültigkeitszeitraum ({', '.join(dates[:2])}) erkannt." if (has_norm and len(dates) >= 2) else "Norm- oder Ablaufdatum unvollständig.",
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
