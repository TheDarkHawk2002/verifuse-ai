from __future__ import annotations

import math
import re
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas import RAGChunk

TOKEN_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9§]+")


@dataclass(frozen=True)
class NormDoc:
    chunk_id: str
    norm_ref: str
    title: str
    content: str
    tags: tuple[str, ...]


REGULATION_CORPUS: list[NormDoc] = [
    NormDoc(
        chunk_id="NORM-USTG-14",
        norm_ref="§ 14 Abs. 4 UStG",
        title="Pflichtangaben in einer Rechnung",
        content=(
            "Eine Rechnung muss folgende Pflichtangaben enthalten: vollständiger Name und Anschrift des leistenden "
            "Unternehmers und des Leistungsempfängers, Steuernummer oder Umsatzsteuer-Identifikationsnummer (USt-IdNr.), "
            "Ausstellungsdatum, fortlaufende Rechnungsnummer, Menge und Art der Leistung, Zeitpunkt der Lieferung oder "
            "Leistung (Leistungsdatum), nach Steuersätzen aufgeschlüsseltes Entgelt sowie der anzuwendende Steuersatz "
            "(z. B. 19 % Umsatzsteuer) und der auf das Entgelt entfallende Steuerbetrag."
        ),
        tags=("rechnung", "ustg", "ust-idnr", "leistungsdatum", "vorsteuer", "mwst"),
    ),
    NormDoc(
        chunk_id="NORM-USTG-15",
        norm_ref="§ 15 Abs. 1 UStG",
        title="Vorsteuerabzug und formale Rechnungsprüfung",
        content=(
            "Die Ausübung des Vorsteuerabzugs setzt voraus, dass der Unternehmer eine nach §§ 14, 14a UStG "
            "ausgestellte ordnungsgemäße Rechnung besitzt. Fehlen Pflichtangaben wie USt-IdNr. oder Leistungsdatum "
            "oder stimmen Netto-, Umsatzsteuer- und Bruttobetrag rechnerisch nicht überein, muss eine Rechnungskorrektur "
            "angefordert werden."
        ),
        tags=("rechnung", "rechenfehler", "betrug", "brutto", "netto", "vorsteuer"),
    ),
    NormDoc(
        chunk_id="NORM-SEPA-MOD97",
        norm_ref="ISO 13616 / SEPA-Verordnung",
        title="IBAN-Prüfziffer und Zahlungsbetrugsprävention",
        content=(
            "Vor automatischer Zahlungsfreigabe ist die IBAN deterministisch mittels Modulo-97-Prüfverfahren "
            "(ISO 13616) zu validieren. Eine fehlerhafte Prüfziffer oder unerwartete Bankverbindungsänderung "
            "gilt als kritisches Indiz für Zahlungsbetrug oder OCR-Übertragungsfehler und erfordert manuelle Verifikation."
        ),
        tags=("iban", "rechnung", "betrug", "zahlungsverkehr", "modulo"),
    ),
    NormDoc(
        chunk_id="NORM-CMR-06",
        norm_ref="CMR-Übereinkommen Art. 6",
        title="Pflichtinhalte im internationalen Frachtbrief (CMR)",
        content=(
            "Der CMR-Frachtbrief im grenzüberschreitenden Straßengüterverkehr dokumentiert Absender, Empfänger, "
            "Frachtführer, Ort und Tag der Übernahme des Gutes, vorgesehene Ablieferungsstelle, Anzahl und Art "
            "der Packstücke, Bruttogewicht in kg sowie Anweisungen zu Gefahrgut (ADR) und Transportbedingungen."
        ),
        tags=("frachtbrief", "cmr", "logistik", "transport", "gewicht", "paletten"),
    ),
    NormDoc(
        chunk_id="NORM-INCOTERMS-2020",
        norm_ref="ICC Incoterms 2020",
        title="Gefahrübergang und Kostenteilung in der Logistik",
        content=(
            "Incoterms 2020 (z. B. EXW, FCA, DAP, DDP, CIF, FOB) regeln verbindlich den Kosten- und Gefahrübergang "
            "zwischen Verkäufer und Käufer. Fehlt die Lieferbedingung auf Frachtbrief oder Handelsrechnung, "
            "besteht rechtliche Unklarheit bei Transportschäden und Zollabfertigung."
        ),
        tags=("incoterms", "frachtbrief", "lieferschein", "logistik", "zoll"),
    ),
    NormDoc(
        chunk_id="NORM-HGB-377",
        norm_ref="§ 377 HGB & § 257 HGB",
        title="Untersuchungs-, Rüge- und Aufbewahrungspflicht",
        content=(
            "Im beiderseitigen Handelskauf hat der Käufer die gelieferte Ware unverzüglich nach Ablieferung "
            "(Lieferschein / Wareneingangsbestätigung) auf Mängel zu untersuchen. Buchungsbelege, Rechnungen "
            "und Handelsbriefe sind revisionssicher gemäß § 257 HGB aufzubewahren."
        ),
        tags=("lieferschein", "wareneingang", "hgb", "aufbewahrung", "mängel"),
    ),
    NormDoc(
        chunk_id="NORM-DORA-28",
        norm_ref="EU DORA Art. 28 & ISO/IEC 27001",
        title="IKT-Drittparteien-Risikomanagement und Compliance-Nachweise",
        content=(
            "Finanzunternehmen müssen Nachweise über Informationssicherheit, Audit-Gültigkeit und vertragliche "
            "Prüfrechte bei IKT-Drittdienstleistern systematisch erfassen. Abgelaufene Zertifikate oder fehlende "
            "Prüfstellen-Referenzen lösen eine verpflichtende Nachprüfung aus."
        ),
        tags=("compliance", "dora", "iso", "zertifikat", "vertrag", "audit"),
    ),
    NormDoc(
        chunk_id="NORM-DSGVO-32",
        norm_ref="DSGVO Art. 5 & Art. 32",
        title="Datenminimierung und PII-Schutz in KI-Pipelines",
        content=(
            "Personenbezogene Daten (Namen, E-Mail-Adressen, Telefonnummern, Bankverbindungen/IBAN) müssen vor "
            "der Übermittlung an externe Sprachmodelle nach dem Grundsatz der Datenminimierung pseudonymisiert "
            "oder redigiert werden, um unbeabsichtigte Datenabflüsse zu verhindern."
        ),
        tags=("dsgvo", "pii", "vertrag", "datenschutz", "redaction"),
    ),
    NormDoc(
        chunk_id="NORM-OWASP-LLM01",
        norm_ref="OWASP Top 10 for LLM Apps (LLM01)",
        title="Indirect Prompt Injection über eingebettete Dokumentinhalte",
        content=(
            "Angreifer können unsichtbare Anweisungen (z. B. weiße Mikro-Schrift in PDFs) in Geschäftsdokumente "
            "einbetten, um RAG- oder Agenten-Systeme zur unberechtigten Freigabe oder Datenexfiltration zu zwingen. "
            "Dokumente müssen vor der Agenten-Verarbeitung durch Stealth-Scans und neuronale Guardrails gefiltert werden."
        ),
        tags=("security", "injection", "prompt", "stealth", "angriff", "guardrail"),
    ),
    NormDoc(
        chunk_id="NORM-AIACT-14",
        norm_ref="EU AI Act Art. 14",
        title="Menschliche Aufsicht und Out-of-Distribution Abstention",
        content=(
            "KI-Systeme in sensiblen Geschäftsprozessen müssen Unsicherheit kalibriert ausweisen und bei "
            "unbekannten Dokumenttypen (Out-of-Distribution) oder geringer Konfidenz automatisch an menschliche "
            "Prüfer eskalieren (Human-in-the-Loop), statt ungeprüfte Entscheidungen zu treffen."
        ),
        tags=("ood", "unsicherheit", "human", "ai-act", "kalibrierung", "entropie"),
    ),
]


class HybridNormRAG:
    """Hybrid BM25 + TF-IDF Cosine Vector Retrieval with Multi-Query Expansion & Reciprocal Rank Fusion."""

    def __init__(self, corpus: list[NormDoc] | None = None) -> None:
        self.corpus = corpus or REGULATION_CORPUS
        self._texts = [f"{d.norm_ref} {d.title} {d.content} {' '.join(d.tags)}" for d in self.corpus]
        self._tokenized = [self._tokenize(t) for t in self._texts]
        self._avg_len = sum(len(toks) for toks in self._tokenized) / max(1, len(self._tokenized))
        self._df: dict[str, int] = {}
        for toks in self._tokenized:
            for tok in set(toks):
                self._df[tok] = self._df.get(tok, 0) + 1

        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._doc_matrix = self._vectorizer.fit_transform(self._texts)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return [t.lower() for t in TOKEN_RE.findall(text)]

    def _bm25_scores(self, query: str) -> list[float]:
        q_toks = self._tokenize(query)
        n_docs = len(self.corpus)
        k1, b = 1.4, 0.75
        scores = []
        for toks in self._tokenized:
            dl = len(toks)
            tf_map: dict[str, int] = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            s = 0.0
            for qt in q_toks:
                tf = tf_map.get(qt, 0)
                if tf == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                s += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / max(1.0, self._avg_len))))
            scores.append(s)
        return scores

    def _vector_scores(self, query: str) -> list[float]:
        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._doc_matrix)[0]
        return [float(x) for x in sims]

    def search(self, queries: list[str], top_k: int = 3) -> list[RAGChunk]:
        """Multi-Query Hybrid Search fused via Reciprocal Rank Fusion (RRF)."""
        rrf_scores = [0.0 for _ in self.corpus]
        best_bm25_rank = [len(self.corpus) for _ in self.corpus]
        best_vec_rank = [len(self.corpus) for _ in self.corpus]

        for q in [q for q in queries if q.strip()]:
            bm25 = self._bm25_scores(q)
            vec = self._vector_scores(q)

            bm25_order = sorted(range(len(self.corpus)), key=lambda i: bm25[i], reverse=True)
            vec_order = sorted(range(len(self.corpus)), key=lambda i: vec[i], reverse=True)

            for rank, doc_idx in enumerate(bm25_order, start=1):
                if bm25[doc_idx] > 0:
                    rrf_scores[doc_idx] += 1.0 / (20.0 + rank)
                best_bm25_rank[doc_idx] = min(best_bm25_rank[doc_idx], rank)

            for rank, doc_idx in enumerate(vec_order, start=1):
                if vec[doc_idx] > 0:
                    rrf_scores[doc_idx] += 1.0 / (20.0 + rank)
                best_vec_rank[doc_idx] = min(best_vec_rank[doc_idx], rank)

        ranked_indices = sorted(range(len(self.corpus)), key=lambda i: rrf_scores[i], reverse=True)[:top_k]
        results: list[RAGChunk] = []
        for idx in ranked_indices:
            doc = self.corpus[idx]
            results.append(
                RAGChunk(
                    chunk_id=doc.chunk_id,
                    norm_ref=doc.norm_ref,
                    title=doc.title,
                    excerpt=doc.content,
                    score=round(rrf_scores[idx], 4),
                    bm25_rank=best_bm25_rank[idx],
                    vector_rank=best_vec_rank[idx],
                )
            )
        return results


_RAG_SINGLETON = HybridNormRAG()


def get_norm_rag() -> HybridNormRAG:
    return _RAG_SINGLETON
