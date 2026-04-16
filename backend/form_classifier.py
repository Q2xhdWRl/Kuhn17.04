"""Classify scanned Zuwendungsbestätigungen into Anlage types 1-12.

Uses a keyword-cascade approach with fuzzy matching against the standardised
header phrases of each official form type (Anhang 37, §§ 10b, 34g EStG).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from backend.models import FormClassification

# ---------------------------------------------------------------------------
# Form type definitions
# ---------------------------------------------------------------------------

@dataclass
class _FormType:
    anlage: int
    zuwendung_type: str  # "Geldzuwendung" | "Sachzuwendung"
    entity_type: str
    title: str
    # Phrases that uniquely identify this form in the header area
    keywords: list[str]
    # Secondary signals found anywhere on the page
    secondary: list[str]


FORM_TYPES: list[_FormType] = [
    _FormType(
        anlage=1,
        zuwendung_type="Geldzuwendung",
        entity_type="Juristische Person des öffentlichen Rechts / öffentliche Dienststelle",
        title="Bestätigung über Geldzuwendungen an inländische juristische Personen des öffentlichen Rechts oder inländische öffentliche Dienststellen",
        keywords=[
            "Geldzuwendungen",
            "juristische Personen des öffentlichen Rechts",
            "öffentliche Dienststellen",
        ],
        secondary=[],
    ),
    _FormType(
        anlage=2,
        zuwendung_type="Sachzuwendung",
        entity_type="Juristische Person des öffentlichen Rechts / öffentliche Dienststelle",
        title="Bestätigung über Sachzuwendungen an inländische juristische Personen des öffentlichen Rechts oder inländische öffentliche Dienststellen",
        keywords=[
            "Sachzuwendungen",
            "juristische Personen des öffentlichen Rechts",
            "öffentliche Dienststellen",
        ],
        secondary=["Genaue Bezeichnung der Sachzuwendung"],
    ),
    _FormType(
        anlage=3,
        zuwendung_type="Geldzuwendung",
        entity_type="Körperschaft / Personenvereinigung / Vermögensmasse (§5 I Nr.9 KStG)",
        title="Bestätigung über Geldzuwendungen/Mitgliedsbeitrag an Körperschaften, Personenvereinigungen oder Vermögensmassen",
        keywords=[
            "Geldzuwendungen/Mitgliedsbeitrag",
            "Körperschaften",
            "Personenvereinigungen",
            "Vermögensmassen",
        ],
        secondary=["Mitgliedsbeitrag", "§ 5 Abs. 1 Nr. 9"],
    ),
    _FormType(
        anlage=4,
        zuwendung_type="Sachzuwendung",
        entity_type="Körperschaft / Personenvereinigung / Vermögensmasse (§5 I Nr.9 KStG)",
        title="Bestätigung über Sachzuwendungen an Körperschaften, Personenvereinigungen oder Vermögensmassen",
        keywords=[
            "Sachzuwendungen",
            "Körperschaften",
            "Personenvereinigungen",
        ],
        secondary=["Genaue Bezeichnung der Sachzuwendung", "§ 5 Abs. 1 Nr. 9"],
    ),
    _FormType(
        anlage=5,
        zuwendung_type="Geldzuwendung",
        entity_type="Politische Partei",
        title="Bestätigung über Geldzuwendungen/Mitgliedsbeitrag an politische Parteien",
        keywords=[
            "Geldzuwendungen/Mitgliedsbeitrag",
            "politische Parteien",
            "Parteiengesetzes",
        ],
        secondary=["§ 34g"],
    ),
    _FormType(
        anlage=6,
        zuwendung_type="Sachzuwendung",
        entity_type="Politische Partei",
        title="Bestätigung über Sachzuwendungen an politische Parteien",
        keywords=[
            "Sachzuwendungen",
            "politische Parteien",
            "Parteiengesetzes",
        ],
        secondary=["Genaue Bezeichnung der Sachzuwendung", "§ 34g"],
    ),
    _FormType(
        anlage=7,
        zuwendung_type="Geldzuwendung",
        entity_type="Unabhängige Wählervereinigung",
        title="Bestätigung über Geldzuwendungen/Mitgliedsbeitrag an unabhängige Wählervereinigungen",
        keywords=[
            "Geldzuwendungen/Mitgliedsbeitrag",
            "Wählervereinigungen",
        ],
        secondary=["Wahlvorschlägen", "Bundesebene", "Landesebene", "Kommunalebene"],
    ),
    _FormType(
        anlage=8,
        zuwendung_type="Sachzuwendung",
        entity_type="Unabhängige Wählervereinigung",
        title="Bestätigung über Sachzuwendungen an unabhängige Wählervereinigungen",
        keywords=[
            "Sachzuwendungen",
            "Wählervereinigungen",
        ],
        secondary=["Genaue Bezeichnung der Sachzuwendung", "Wahlvorschlägen"],
    ),
    _FormType(
        anlage=9,
        zuwendung_type="Geldzuwendung",
        entity_type="Stiftung des öffentlichen Rechts",
        title="Bestätigung über Geldzuwendungen an inländische Stiftungen des öffentlichen Rechts",
        keywords=[
            "Geldzuwendungen",
            "Stiftungen des öffentlichen Rechts",
        ],
        secondary=["Vermögensstock", "Vermögen"],
    ),
    _FormType(
        anlage=10,
        zuwendung_type="Sachzuwendung",
        entity_type="Stiftung des öffentlichen Rechts",
        title="Bestätigung über Sachzuwendungen an inländische Stiftungen des öffentlichen Rechts",
        keywords=[
            "Sachzuwendungen",
            "Stiftungen des öffentlichen Rechts",
        ],
        secondary=["Genaue Bezeichnung der Sachzuwendung", "Vermögensstock"],
    ),
    _FormType(
        anlage=11,
        zuwendung_type="Geldzuwendung",
        entity_type="Stiftung des privaten Rechts",
        title="Bestätigung über Geldzuwendungen an inländische Stiftungen des privaten Rechts",
        keywords=[
            "Geldzuwendungen",
            "Stiftungen des privaten Rechts",
        ],
        secondary=["Vermögensstock", "Vermögen"],
    ),
    _FormType(
        anlage=12,
        zuwendung_type="Sachzuwendung",
        entity_type="Stiftung des privaten Rechts",
        title="Bestätigung über Sachzuwendungen an inländische Stiftungen des privaten Rechts",
        keywords=[
            "Sachzuwendungen",
            "Stiftungen des privaten Rechts",
        ],
        secondary=["Genaue Bezeichnung der Sachzuwendung", "Vermögensstock"],
    ),
]


# ---------------------------------------------------------------------------
# Helper: reconstruct page text from OCR words
# ---------------------------------------------------------------------------

def _reconstruct_text(words: list[dict], max_y_fraction: float = 1.0,
                      image_height: int | None = None) -> str:
    """Sort OCR words by position and join into a single text string.

    If *max_y_fraction* < 1.0 and *image_height* is given, only words in
    the top portion of the page are included.
    """
    filtered = words
    if max_y_fraction < 1.0 and image_height:
        max_y = image_height * max_y_fraction
        filtered = [w for w in words if w["bbox"]["y"] < max_y]

    # Sort top-to-bottom then left-to-right
    sorted_words = sorted(filtered, key=lambda w: (w["bbox"]["y"], w["bbox"]["x"]))
    return " ".join(w["text"] for w in sorted_words)


# ---------------------------------------------------------------------------
# Step 1: detect "Anlage N" marker
# ---------------------------------------------------------------------------

_ANLAGE_RE = re.compile(r"[Aa]nlage\s*(\d{1,2})")


def _detect_anlage_marker(words: list[dict], image_height: int) -> int | None:
    """Try to find 'Anlage N' in the top 20% of the page."""
    header_text = _reconstruct_text(words, max_y_fraction=0.20, image_height=image_height)
    m = _ANLAGE_RE.search(header_text)
    if m:
        num = int(m.group(1))
        if 1 <= num <= 12:
            return num
    return None


# ---------------------------------------------------------------------------
# Step 2: score each form type by keyword match
# ---------------------------------------------------------------------------

def _score_form_type(form: _FormType, header_text: str, full_text: str) -> float:
    """Compute a 0-100 match score for a form type against OCR text."""
    score = 0.0
    total_weight = 0.0

    # Primary keywords (matched against header area, weighted heavily)
    for kw in form.keywords:
        weight = 10.0
        total_weight += weight
        ratio = fuzz.partial_ratio(kw.lower(), header_text.lower())
        score += weight * (ratio / 100.0)

    # Secondary keywords (matched against full page, lower weight)
    for kw in form.secondary:
        weight = 3.0
        total_weight += weight
        ratio = fuzz.partial_ratio(kw.lower(), full_text.lower())
        score += weight * (ratio / 100.0)

    return (score / total_weight * 100.0) if total_weight > 0 else 0.0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def classify_form(words: list[dict], image_height: int) -> FormClassification:
    """Classify a scanned Zuwendungsbestätigung into one of the 12 Anlage types.

    Parameters
    ----------
    words : list[dict]
        OCR word detections as returned by ``ocr_engine.run_ocr``.
    image_height : int
        Height of the source image in pixels (used for spatial filtering).

    Returns
    -------
    FormClassification
        The best-matching form type with confidence score.
    """
    # Try direct Anlage marker detection first
    marker = _detect_anlage_marker(words, image_height)

    # Build text representations
    header_text = _reconstruct_text(words, max_y_fraction=0.35, image_height=image_height)
    full_text = _reconstruct_text(words)

    # Score all 12 types
    scores: list[tuple[float, _FormType, list[str]]] = []
    for ft in FORM_TYPES:
        s = _score_form_type(ft, header_text, full_text)
        # Boost score if Anlage marker matches
        if marker is not None and ft.anlage == marker:
            s = min(100.0, s + 25.0)
        matched = [kw for kw in ft.keywords
                    if fuzz.partial_ratio(kw.lower(), header_text.lower()) > 70]
        scores.append((s, ft, matched))

    scores.sort(key=lambda x: x[0], reverse=True)
    best_score, best_ft, best_matched = scores[0]

    return FormClassification(
        anlage_number=best_ft.anlage,
        zuwendung_type=best_ft.zuwendung_type,
        entity_type=best_ft.entity_type,
        title=best_ft.title,
        confidence=round(best_score / 100.0, 2),
        matching_keywords=best_matched,
    )
