#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OCR engine combining EasyOCR and RapidOCR for maximum word detection.
Processes images and returns detected words with bounding boxes.
"""

import json
import os
import re
import easyocr
import cv2
import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR


def load_image(image_path, rotation_ccw=0):
    """Load image and apply rotation if needed. Returns BGR numpy array."""
    img = Image.open(image_path)
    if rotation_ccw:
        img = img.rotate(rotation_ccw, expand=True)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _polygon_to_bbox(polygon):
    """Compute axis-aligned bounding box from a 4-point polygon."""
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x_min, y_min = min(xs), min(ys)
    return {
        "x": x_min, "y": y_min,
        "width": max(1, max(xs) - x_min),
        "height": max(1, max(ys) - y_min),
    }


def _interpolate_sub_polygon(polygon, t_start, t_end):
    """Interpolate a sub-region of a 4-point polygon along its text direction.

    polygon: [top_left, top_right, bottom_right, bottom_left]
    t_start, t_end: 0.0–1.0 along the text reading direction (left→right).
    """
    tl = np.array(polygon[0], dtype=float)
    tr = np.array(polygon[1], dtype=float)
    br = np.array(polygon[2], dtype=float)
    bl = np.array(polygon[3], dtype=float)

    new_tl = tl + (tr - tl) * t_start
    new_tr = tl + (tr - tl) * t_end
    new_br = bl + (br - bl) * t_end
    new_bl = bl + (br - bl) * t_start

    return [[int(round(p[0])), int(round(p[1]))]
            for p in [new_tl, new_tr, new_br, new_bl]]


def _split_token(text, polygon, confidence):
    """Split merged OCR tokens into sub-words, preserving polygon orientation."""
    if len(text) <= 1:
        return None

    # Split on digit/letter transitions and around math operators
    parts = re.split(
        r'(?<=[a-zA-ZäöüÄÖÜß])(?=\d)|(?<=\d)(?=[a-zA-ZäöüÄÖÜß])|(?<=[\w])([·:*×÷\-;.](?=[\d]))|(?<=\d)([·:*×÷\-;.](?=[a-zA-ZäöüÄÖÜß\d]))',
        text
    )
    parts = [p for p in parts if p is not None and p]

    if len(parts) <= 1:
        return None

    total_chars = max(1, sum(len(p) for p in parts))
    words = []
    chars_so_far = 0

    for part in parts:
        t_start = chars_so_far / total_chars
        t_end = (chars_so_far + max(1, len(part))) / total_chars
        chars_so_far += max(1, len(part))

        sub_poly = _interpolate_sub_polygon(polygon, t_start, t_end)
        words.append({
            "text": part,
            "bbox": _polygon_to_bbox(sub_poly),
            "polygon": sub_poly,
            "confidence": float(confidence),
        })

    return words


def _tokenize_to_words(text, polygon, confidence):
    """Split a text string into individual word entries with interpolated polygons."""
    tokens = text.split()
    if not tokens:
        return []

    words = []
    total_chars = sum(len(t) for t in tokens) + max(0, len(tokens) - 1)
    chars_so_far = 0

    for token in tokens:
        if len(tokens) > 1:
            t_start = chars_so_far / max(1, total_chars)
            t_end = (chars_so_far + len(token)) / max(1, total_chars)
            chars_so_far += len(token) + 1
        else:
            t_start, t_end = 0.0, 1.0

        sub_poly = _interpolate_sub_polygon(polygon, t_start, t_end)

        # Try splitting merged tokens (e.g., "192:3")
        split_result = _split_token(token, sub_poly, confidence)
        if split_result:
            words.extend(split_result)
        else:
            words.append({
                "text": token,
                "bbox": _polygon_to_bbox(sub_poly),
                "polygon": sub_poly,
                "confidence": float(confidence),
            })

    return words


def _parse_easyocr_results(results):
    """Convert EasyOCR results to word-level format, preserving oriented polygons."""
    words = []
    for (polygon, text, confidence) in results:
        text = text.strip()
        if not text:
            continue
        pts = [[int(round(p[0])), int(round(p[1]))] for p in polygon]
        words.extend(_tokenize_to_words(text, pts, confidence))
    return words


def _parse_rapidocr_results(results):
    """Convert RapidOCR results to word-level format, preserving oriented polygons."""
    if not results:
        return []
    words = []
    for (polygon, text, confidence) in results:
        text = text.strip()
        if not text:
            continue
        pts = [[int(round(p[0])), int(round(p[1]))] for p in polygon]
        words.extend(_tokenize_to_words(text, pts, confidence))
    return words


def _has_overlap(word, existing_words, iou_threshold=0.3):
    """Check if a word's bbox overlaps significantly with any existing word."""
    b = word["bbox"]
    for ew in existing_words:
        eb = ew["bbox"]
        x1 = max(b["x"], eb["x"])
        y1 = max(b["y"], eb["y"])
        x2 = min(b["x"] + b["width"], eb["x"] + eb["width"])
        y2 = min(b["y"] + b["height"], eb["y"] + eb["height"])
        if x2 <= x1 or y2 <= y1:
            continue
        intersection = (x2 - x1) * (y2 - y1)
        area1 = b["width"] * b["height"]
        area2 = eb["width"] * eb["height"]
        union = area1 + area2 - intersection
        if union > 0 and intersection / union > iou_threshold:
            return True
    return False


def _merge_word_lists(*word_lists):
    """Merge multiple word lists, avoiding overlapping duplicates."""
    merged = list(word_lists[0]) if word_lists else []
    for wl in word_lists[1:]:
        for w in wl:
            if not _has_overlap(w, merged, iou_threshold=0.2):
                merged.append(w)
    return merged


def run_ocr(image_path, rotation_ccw=0, easyocr_reader=None, rapidocr_engine=None):
    """Run OCR with EasyOCR + RapidOCR combined, parallelized for speed."""
    from concurrent.futures import ThreadPoolExecutor

    if easyocr_reader is None:
        easyocr_reader = get_easyocr_reader()
    if rapidocr_engine is None:
        rapidocr_engine = get_rapidocr_engine()

    img = load_image(image_path, rotation_ccw)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Pre-compute images needed by various passes
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced_rgb = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2RGB)

    h, w_img = img.shape[:2]
    footer_y = int(h * 0.85)
    scale = 3.0
    footer_up = cv2.resize(img[footer_y:, :], None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_CUBIC)
    footer_up_rgb = cv2.cvtColor(footer_up, cv2.COLOR_BGR2RGB)

    # --- Define pass functions ---
    def easyocr_pass1():
        r = easyocr_reader.readtext(img, paragraph=False)
        return _parse_easyocr_results(r)

    def easyocr_pass2():
        r = easyocr_reader.readtext(
            img, paragraph=False,
            low_text=0.3, text_threshold=0.3, link_threshold=0.2,
            mag_ratio=1.5,
        )
        return _parse_easyocr_results(r)

    def easyocr_footer():
        r = easyocr_reader.readtext(footer_up, paragraph=False, mag_ratio=1.5,
                                     low_text=0.3, text_threshold=0.3)
        words = _parse_easyocr_results(r)
        _scale_footer_words(words, scale, footer_y)
        return words

    def rapid_pass1():
        r, _ = rapidocr_engine(img_rgb)
        return _parse_rapidocr_results(r)

    def rapid_clahe():
        r, _ = rapidocr_engine(enhanced_rgb)
        return _parse_rapidocr_results(r)

    def rapid_footer():
        r, _ = rapidocr_engine(footer_up_rgb)
        words = _parse_rapidocr_results(r)
        _scale_footer_words(words, scale, footer_y)
        return words

    # --- Run EasyOCR group and RapidOCR group in parallel ---
    # EasyOCR is not thread-safe (shared PyTorch model), so its passes run sequentially.
    # RapidOCR (ONNX Runtime) is also sequential within its group.
    # But the two GROUPS run in parallel on separate cores.

    def all_easyocr():
        w1 = easyocr_pass1()
        w2 = easyocr_pass2()
        w3 = easyocr_footer()
        return w1, w2, w3

    def all_rapid():
        w1 = rapid_pass1()
        w2 = rapid_clahe()
        w3 = rapid_footer()
        return w1, w2, w3

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_easy = pool.submit(all_easyocr)
        fut_rapid = pool.submit(all_rapid)
        words1, words2, words5e = fut_easy.result()
        words3, words4, words5r = fut_rapid.result()

    all_words = _merge_word_lists(words1, words2, words3, words4, words5r, words5e)
    return all_words


def _scale_footer_words(words, scale, footer_y):
    """Scale footer-crop bboxes and polygons back to original image coordinates."""
    for w in words:
        w["polygon"] = [[int(p[0] / scale), int(p[1] / scale) + footer_y]
                        for p in w["polygon"]]
        w["bbox"] = _polygon_to_bbox(w["polygon"])


def get_easyocr_reader():
    """Initialize EasyOCR reader."""
    return easyocr.Reader(["de", "en"], gpu=False)


def get_rapidocr_engine():
    """Initialize RapidOCR engine."""
    return RapidOCR()


def process_dataset(examples_dir):
    """Process all images in the examples directory."""
    test_data_dir = os.path.join(examples_dir, "test_data")
    dataset_path = os.path.join(test_data_dir, "dataset.json")

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    easyocr_reader = get_easyocr_reader()
    rapidocr_engine = get_rapidocr_engine()
    results = {}

    for img_data in dataset["images"]:
        img_file = img_data["image_file"]
        img_path = os.path.join(examples_dir, img_file)
        rotation = img_data.get("needs_rotation_degrees_ccw", 0)

        print(f"Processing {img_file} (rotation: {rotation}°)...")
        words = run_ocr(img_path, rotation_ccw=rotation,
                        easyocr_reader=easyocr_reader,
                        rapidocr_engine=rapidocr_engine)
        results[img_file] = words
        print(f"  Found {len(words)} words")

    return results


if __name__ == "__main__":
    examples_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
    results = process_dataset(examples_dir)

    output_path = os.path.join(examples_dir, "test_data", "ocr_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {output_path}")
