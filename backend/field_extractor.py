"""Robust field extraction from OCR words — layout-independent.

Two-pass detection strategy per field:
  Pass 1 – ANCHOR match:  fuzzy-match the broad synonym list against the
           OCR text.  Multiple hits boost confidence.
  Pass 2 – REGEX match:   if the field defines regex_patterns, scan the
           *entire* OCR text for direct value matches (currency amounts,
           dates, number words).  A regex hit → 100 % confidence.

The final result per field is the better of the two passes.
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz

from backend.field_definitions import FieldDef, get_fields_for_anlage
from backend.models import ExtractedField, FormClassification, OCRWord


# ---------------------------------------------------------------------------
# Template word filter (unchanged)
# ---------------------------------------------------------------------------

_TEMPLATE_PHRASES = {
    "aussteller", "bezeichnung", "anschrift", "name", "zuwendenden",
    "betrag", "zuwendung", "ziffern", "buchstaben", "tag",
    "wird", "bestätigt", "dass", "die", "der", "des", "den", "dem",
    "nur", "zur", "förderung", "angabe", "begünstigten", "zwecks",
    "zwecke", "begünstigter", "verwendet",
    "handelt", "sich", "um", "verzicht", "auf", "erstattung", "von",
    "aufwendungen", "im", "sinne", "einkommensteuergesetzes",
    "an", "inländische", "juristische", "personen", "öffentlichen",
    "rechts", "oder", "inländischen", "öffentliche", "dienststellen",
    "dienststelle", "person",
    "es", "bestätigung", "über", "geldzuwendungen", "sachzuwendungen",
    "in", "und", "ort", "datum", "unterschrift", "zuwendungsempfängers",
    "hinweis", "wer", "vorsätzlich", "grob", "fahrlässig",
    "mitgliedsbeitrag", "körperschaften", "personenvereinigungen",
    "vermögensmassen", "politische", "parteien", "wählervereinigungen",
    "stiftungen", "privaten",
    "genaue", "sachzuwendung", "alter", "zustand", "kaufpreis", "usw",
    "ja", "nein",
    "-", "--", "---", "~", "0", "q", "d",
}


def _is_template_word(text: str) -> bool:
    cleaned = text.strip().lower().rstrip(".,;:()!?")
    if cleaned in _TEMPLATE_PHRASES:
        return True
    if len(cleaned) <= 1 and not cleaned.isdigit():
        return True
    return False


def _filter_non_template(words: list[dict]) -> list[dict]:
    return [w for w in words if not _is_template_word(w["text"])]


def _words_to_text(words: list[dict]) -> str:
    s = sorted(words, key=lambda w: (w["bbox"]["y"], w["bbox"]["x"]))
    return " ".join(w["text"] for w in s)


# ---------------------------------------------------------------------------
# Pass 1: Anchor-based detection (fuzzy synonym matching)
# ---------------------------------------------------------------------------

def _find_anchor_multi(words: list[dict], phrases: list[str],
                       y_range: tuple[float, float],
                       image_height: int,
                       threshold: int = 58) -> tuple[dict | None, int, float]:
    """Find anchor and count how many distinct synonym phrases match.

    Returns (best_bbox, hit_count, best_score).
    """
    y_min = y_range[0] * image_height
    y_max = y_range[1] * image_height
    candidates = [w for w in words if y_min <= w["bbox"]["y"] <= y_max]
    if not candidates:
        return None, 0, 0.0

    sorted_cands = sorted(candidates, key=lambda w: (w["bbox"]["y"], w["bbox"]["x"]))
    full_text = " ".join(w["text"] for w in sorted_cands).lower()

    best_score = 0.0
    best_bbox = None
    hit_count = 0

    for phrase in phrases:
        phrase_lower = phrase.lower()
        # Quick pre-check: does any part of the phrase appear at all?
        phrase_ratio = fuzz.partial_ratio(phrase_lower, full_text)
        if phrase_ratio < threshold:
            continue

        # Count this phrase as a hit
        hit_count += 1

        # Find spatial location via sliding window
        phrase_wc = len(phrase.split())
        window_size = max(phrase_wc, 2)

        for i in range(len(sorted_cands)):
            window = sorted_cands[i:i + window_size + 3]
            if not window:
                continue
            first_y = window[0]["bbox"]["y"]
            lh = max(w["bbox"]["height"] for w in window[:1]) * 2.5
            window = [w for w in window if abs(w["bbox"]["y"] - first_y) < lh]

            wt = " ".join(w["text"] for w in window)
            score = fuzz.partial_ratio(phrase_lower, wt.lower())

            if score > best_score and score >= threshold:
                best_score = score
                xs = [w["bbox"]["x"] for w in window]
                ys = [w["bbox"]["y"] for w in window]
                x2 = [w["bbox"]["x"] + w["bbox"]["width"] for w in window]
                y2 = [w["bbox"]["y"] + w["bbox"]["height"] for w in window]
                best_bbox = {
                    "x": min(xs), "y": min(ys),
                    "width": max(x2) - min(xs),
                    "height": max(y2) - min(ys),
                }

    return best_bbox, hit_count, best_score


# ---------------------------------------------------------------------------
# Pass 2: Regex-based value detection (layout-independent)
# ---------------------------------------------------------------------------

def _regex_scan(full_text: str, patterns: list[str]) -> list[str]:
    """Return all regex matches found in the full OCR text."""
    matches: list[str] = []
    for pat in patterns:
        for m in re.finditer(pat, full_text, re.IGNORECASE):
            val = m.group(0).strip()
            if val and val not in matches:
                matches.append(val)
    return matches


# ---------------------------------------------------------------------------
# Search-region helpers
# ---------------------------------------------------------------------------

def _region_below(anchor: dict, img_w: int, img_h: int, sh: float) -> dict:
    return {"x": 0, "y": anchor["y"] + anchor["height"],
            "width": img_w, "height": sh * img_h}


def _region_within(anchor: dict, img_w: int, img_h: int, sh: float) -> dict:
    return {"x": 0, "y": anchor["y"],
            "width": img_w, "height": sh * img_h}


def _collect_in_region(words: list[dict], r: dict) -> list[dict]:
    out = []
    for w in words:
        cx = w["bbox"]["x"] + w["bbox"]["width"] / 2
        cy = w["bbox"]["y"] + w["bbox"]["height"] / 2
        if r["x"] <= cx <= r["x"] + r["width"] and r["y"] <= cy <= r["y"] + r["height"]:
            out.append(w)
    return out


# ---------------------------------------------------------------------------
# Checkbox detection
# ---------------------------------------------------------------------------

def _detect_checkbox(words: list[dict], anchor: dict,
                     img_h: int, img_w: int,
                     search_height: float) -> tuple[str | None, float]:
    region = {"x": 0, "y": anchor["y"] - img_h * 0.01,
              "width": img_w, "height": search_height * img_h}
    nearby = _collect_in_region(words, region)

    markers = {"x", "✓", "✗", "☒", "☑"}
    for w in nearby:
        if w["text"].strip().lower() in markers:
            return w["text"].strip().upper(), 0.85

    has_ja = any(w["text"].strip().lower() == "ja" for w in nearby)
    has_nein = any(w["text"].strip().lower() == "nein" for w in nearby)

    if has_ja and has_nein:
        return "Ja/Nein vorhanden", 0.6
    if has_ja:
        return "Ja", 0.75
    if has_nein:
        return "Nein", 0.75

    non_tpl = _filter_non_template(nearby)
    if non_tpl:
        return "vorhanden", 0.5
    return None, 0.0


# ---------------------------------------------------------------------------
# Confidence helpers
# ---------------------------------------------------------------------------

def _anchor_confidence(hit_count: int, best_score: float) -> float:
    """More synonym hits → higher confidence (capped at 1.0)."""
    base = best_score / 100.0          # 0.0–1.0
    bonus = min(hit_count - 1, 4) * 0.08  # up to +0.32 for 5+ hits
    return min(1.0, round(base + bonus, 2))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_fields(words: list[dict], classification: FormClassification,
                   image_path: str, image_height: int,
                   image_width: int) -> list[ExtractedField]:
    """Extract all fields using a dual-pass strategy (anchor + regex)."""

    field_defs = get_fields_for_anlage(classification.anlage_number)
    full_text = _words_to_text(words)
    results: list[ExtractedField] = []

    for fd in field_defs:
        # === Pass 1: Anchor matching ===
        anchor, hits, score = _find_anchor_multi(
            words, fd.anchor_phrases, fd.y_range, image_height
        )

        anchor_result = None

        if anchor is not None:
            conf = _anchor_confidence(hits, score)

            if fd.field_type == "checkbox":
                val, cconf = _detect_checkbox(
                    words, anchor, image_height, image_width, fd.search_height
                )
                # Boost checkbox conf by synonym hits
                cconf = min(1.0, cconf + min(hits - 1, 3) * 0.05)
                status = "found" if val and cconf >= 0.6 else (
                    "uncertain" if val else "missing")
                anchor_result = ExtractedField(
                    field_key=fd.key, label=fd.label,
                    value=val, confidence=round(cconf, 2), status=status,
                )

            elif fd.field_type == "textblock":
                region = _region_within(anchor, image_width, image_height, fd.search_height)
                rw = _collect_in_region(words, region)
                non_tpl = _filter_non_template(rw)
                if non_tpl:
                    vt = _words_to_text(non_tpl)
                    avg = sum(w.get("confidence", 0.5) for w in non_tpl) / len(non_tpl)
                    avg = min(1.0, avg + min(hits - 1, 3) * 0.05)
                    anchor_result = ExtractedField(
                        field_key=fd.key, label=fd.label,
                        value=vt, confidence=round(avg, 2),
                        status="found" if avg >= 0.5 else "uncertain",
                    )
                else:
                    anchor_result = ExtractedField(
                        field_key=fd.key, label=fd.label,
                        value="(Textblock erkannt)", confidence=conf,
                        status="found",
                    )

            else:  # text / amount / date
                region = _region_below(anchor, image_width, image_height, fd.search_height)
                rw = _collect_in_region(words, region)
                non_tpl = _filter_non_template(rw)
                if non_tpl:
                    vt = _words_to_text(non_tpl)
                    avg = sum(w.get("confidence", 0.5) for w in non_tpl) / len(non_tpl)
                    avg = min(1.0, avg + min(hits - 1, 3) * 0.05)
                    anchor_result = ExtractedField(
                        field_key=fd.key, label=fd.label,
                        value=vt, confidence=round(avg, 2),
                        status="found" if avg >= 0.5 else "uncertain",
                        source_words=[
                            OCRWord(text=w["text"], bbox=w["bbox"],
                                    polygon=w.get("polygon", []),
                                    confidence=w.get("confidence", 0.0),
                                    word_score=w.get("word_score", 0.0))
                            for w in non_tpl
                        ],
                    )
                else:
                    anchor_result = ExtractedField(
                        field_key=fd.key, label=fd.label,
                        value="(Feld leer)", confidence=round(conf * 0.4, 2),
                        status="uncertain",
                    )

        # === Pass 2: Regex fallback (only for fields with regex_patterns) ===
        regex_result = None

        if fd.regex_patterns:
            regex_matches = _regex_scan(full_text, fd.regex_patterns)
            if regex_matches:
                regex_result = ExtractedField(
                    field_key=fd.key, label=fd.label,
                    value=regex_matches[0],    # best/first match
                    confidence=1.0,            # regex hit = 100%
                    status="found",
                )

        # === Pick the better result ===
        if regex_result and anchor_result:
            # Regex always wins on confidence, but keep anchor value if regex
            # only found a pattern fragment and anchor found a richer value
            best = regex_result if regex_result.confidence >= anchor_result.confidence else anchor_result
        elif regex_result:
            best = regex_result
        elif anchor_result:
            best = anchor_result
        else:
            best = ExtractedField(
                field_key=fd.key, label=fd.label,
                value=None, confidence=0.0, status="missing",
            )

        results.append(best)

    return results
