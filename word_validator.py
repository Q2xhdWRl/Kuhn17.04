#!/usr/bin/env python3
"""Lightweight word plausibility scoring for OCR output.

Uses pyspellchecker (German + English dictionaries) to check whether
OCR-detected text looks like a real word. Produces a word_score that
blends OCR engine confidence with dictionary plausibility.
"""

import re
from spellchecker import SpellChecker


class WordValidator:
    """Scores OCR words by dictionary plausibility. Loads ~4MB of word data."""

    def __init__(self):
        self.de = SpellChecker(language="de")
        self.en = SpellChecker(language="en")

    def plausibility(self, text: str) -> float:
        """Return 0.0–1.0 plausibility that *text* is a real word."""
        if not text or not text.strip():
            return 0.0

        t = text.strip()

        # Numbers, math expressions, pure symbols → always valid
        if re.match(r'^[\d\s.,;:+\-*/=()!?€$%°²³]+$', t):
            return 1.0

        # Single or two characters → likely label (a), b), I, …)
        if len(t) <= 2:
            return 0.9

        lower = t.lower()

        # Dictionary check (exact)
        if self._known(lower):
            return 1.0

        # Strip surrounding punctuation and retry
        stripped = re.sub(r'[^\w]+$', '', re.sub(r'^[^\w]+', '', lower))
        if stripped and self._known(stripped):
            return 1.0

        # --- Heuristic checks for unknown words ---
        letters = re.sub(r'[^a-zäöüß]', '', lower)
        if not letters:
            return 0.6  # no letters at all (symbol mix)

        # No vowels in 3+ letter word → likely garbage
        if len(letters) >= 3 and not re.search(r'[aeiouyäöü]', letters):
            return 0.15

        # Excessive repeated chars (aaaa, llll) → garbage
        if re.search(r'(.)\1{3,}', letters):
            return 0.1

        # Very long consonant clusters → suspicious
        if re.search(r'[^aeiouyäöü]{5,}', letters):
            return 0.3

        # Default: plausible unknown (proper noun, compound word, etc.)
        return 0.65

    def score(self, text: str, ocr_confidence: float) -> float:
        """Blend OCR confidence with word plausibility into final score."""
        p = self.plausibility(text)
        # Weight plausibility more than raw OCR confidence
        return round(ocr_confidence * 0.35 + p * 0.65, 2)

    def _known(self, word: str) -> bool:
        return bool(self.de.known([word]) or self.en.known([word]))
