"""Test the full OCR pipeline against sample Anlagen."""

import json
import os
import sys
import time

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ocr_engine import get_easyocr_reader, get_rapidocr_engine, run_ocr
from word_validator import WordValidator
from backend.form_classifier import classify_form
from backend.field_extractor import extract_fields
from backend.completeness_validator import validate_completeness
from backend.pdf_handler import pdf_to_images, cleanup_temp_images
import cv2


def test_image(image_path, easyocr_reader, rapidocr_engine, word_validator):
    """Run the full pipeline on a single image and return results."""
    basename = os.path.basename(image_path)
    print(f"\n{'='*70}")
    print(f"  Testing: {basename}")
    print(f"{'='*70}")

    # Handle PDF
    temp_images = []
    if image_path.lower().endswith('.pdf'):
        temp_images = pdf_to_images(image_path)
        if not temp_images:
            print("  ERROR: PDF conversion failed")
            return None
        actual_path = temp_images[0]
    else:
        actual_path = image_path

    # Step 1: OCR
    t0 = time.time()
    words = run_ocr(actual_path, easyocr_reader=easyocr_reader, rapidocr_engine=rapidocr_engine)
    ocr_time = time.time() - t0
    print(f"  OCR: {len(words)} Wörter erkannt ({ocr_time:.1f}s)")

    # Score words
    for w in words:
        w["word_score"] = word_validator.score(w["text"], w.get("confidence", 0.5))

    # Get image dimensions
    img = cv2.imread(actual_path)
    if img is None:
        print("  ERROR: Could not load image")
        if temp_images:
            cleanup_temp_images(temp_images)
        return None
    img_h, img_w = img.shape[:2]

    # Step 2: Classify
    classification = classify_form(words, img_h)
    print(f"  Klassifikation: Anlage {classification.anlage_number} "
          f"(Konfidenz: {classification.confidence:.0%})")
    print(f"  Typ: {classification.zuwendung_type}")
    print(f"  Empfänger: {classification.entity_type}")
    print(f"  Keywords: {classification.matching_keywords}")

    # Step 3: Extract fields
    fields = extract_fields(words, classification, actual_path, img_h, img_w)

    # Step 4: Validate
    result = validate_completeness(fields, classification)

    print(f"\n  Vollständigkeit: {result.completeness_score:.0%} ({result.status.upper()})")
    print(f"  Pflichtfelder: {result.mandatory_found}/{result.mandatory_total}")

    print(f"\n  Felder:")
    for f in fields:
        status_icon = {"found": "+", "uncertain": "?", "missing": "X"}[f.status]
        value_preview = (f.value[:60] + "...") if f.value and len(f.value) > 60 else (f.value or "-")
        print(f"    [{status_icon}] {f.label}")
        print(f"        Wert: {value_preview}  (Konfidenz: {f.confidence:.0%})")

    if result.warnings:
        print(f"\n  Warnungen:")
        for w in result.warnings:
            print(f"    ! {w}")

    # Show first 30 OCR words for quality check
    print(f"\n  OCR-Wörter (erste 30):")
    sorted_words = sorted(words, key=lambda w: (w["bbox"]["y"], w["bbox"]["x"]))
    for w in sorted_words[:30]:
        score_str = f"{w.get('word_score', 0):.2f}"
        conf_str = f"{w.get('confidence', 0):.2f}"
        print(f"    '{w['text']}' (conf={conf_str}, score={score_str})")

    if temp_images:
        cleanup_temp_images(temp_images)

    return {
        "file": basename,
        "ocr_words": len(words),
        "ocr_time": round(ocr_time, 1),
        "anlage": classification.anlage_number,
        "classification_confidence": classification.confidence,
        "completeness": result.completeness_score,
        "status": result.status,
        "mandatory_found": result.mandatory_found,
        "mandatory_total": result.mandatory_total,
        "warnings_count": len(result.warnings),
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Initialize engines once
    print("Initializing OCR engines...")
    t0 = time.time()
    easyocr_reader = get_easyocr_reader()
    rapidocr_engine = get_rapidocr_engine()
    wv = WordValidator()
    print(f"Engines ready ({time.time()-t0:.1f}s)\n")

    # Collect test files
    test_files = []
    for f in sorted(os.listdir(base_dir)):
        if f.startswith("anlage") and (f.endswith(".jpg") or f.endswith(".pdf")):
            test_files.append(os.path.join(base_dir, f))

    # Test a subset for speed: anlage1, anlage2, anlage3, anlage5, anlage9, anlage13.pdf
    subset = ["anlage1.jpg", "anlage2.jpg", "anlage3.jpg", "anlage5.jpg", "anlage9.jpg", "anlage13.pdf"]
    test_files = [os.path.join(base_dir, f) for f in subset if os.path.exists(os.path.join(base_dir, f))]

    print(f"Testing {len(test_files)} files...")

    results = []
    for path in test_files:
        r = test_image(path, easyocr_reader, rapidocr_engine, wv)
        if r:
            results.append(r)

    # Summary
    print(f"\n\n{'='*70}")
    print(f"  ZUSAMMENFASSUNG")
    print(f"{'='*70}")
    print(f"  {'Datei':<18} {'Anlage':>6} {'Konf.':>6} {'Wörter':>7} {'Zeit':>6} {'Vollst.':>8} {'Status':>8}")
    print(f"  {'-'*18} {'-'*6} {'-'*6} {'-'*7} {'-'*6} {'-'*8} {'-'*8}")
    for r in results:
        print(f"  {r['file']:<18} {r['anlage']:>6} {r['classification_confidence']:>5.0%} "
              f"{r['ocr_words']:>7} {r['ocr_time']:>5.1f}s {r['completeness']:>7.0%} "
              f"{r['status']:>8}")


if __name__ == "__main__":
    main()
