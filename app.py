"""FastAPI application for the Spendenbescheinigung OCR validation tool."""

from __future__ import annotations

import base64
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.completeness_validator import validate_completeness
from backend.field_extractor import extract_fields
from backend.form_classifier import classify_form, FORM_TYPES
from backend.models import ValidationResult
from backend.pdf_handler import cleanup_temp_images, pdf_to_images
from ocr_engine import get_easyocr_reader, get_rapidocr_engine, run_ocr
from word_validator import WordValidator

# ---------------------------------------------------------------------------
# Globals (initialized at startup)
# ---------------------------------------------------------------------------
easyocr_reader = None
rapidocr_engine = None
word_validator = None

BASE_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize heavy OCR models once at startup."""
    global easyocr_reader, rapidocr_engine, word_validator
    print("Initializing OCR engines (this may take a moment)...")
    easyocr_reader = get_easyocr_reader()
    rapidocr_engine = get_rapidocr_engine()
    word_validator = WordValidator()
    print("OCR engines ready.")
    yield


app = FastAPI(
    title="Spendenbescheinigung Prüftool",
    description="OCR-basierte Vollständigkeitsprüfung von Zuwendungsbestätigungen",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(BASE_DIR / "templates" / "index.html")


@app.get("/api/templates")
async def get_form_templates():
    """Return the list of 12 form types for reference."""
    return [
        {
            "anlage": ft.anlage,
            "zuwendung_type": ft.zuwendung_type,
            "entity_type": ft.entity_type,
            "title": ft.title,
        }
        for ft in FORM_TYPES
    ]


@app.post("/api/upload")
async def upload_and_validate(files: list[UploadFile] = File(...)):
    """Upload one or more files that together form ONE Spendenbescheinigung.

    All pages/files are OCR'd individually, then their results are merged
    into a single combined validation. Fields found on ANY page count as
    found. Classification comes from the page with the highest confidence.
    """
    page_results: list[dict] = []
    filenames: list[str] = []

    for file in files:
        suffix = Path(file.filename or "upload").suffix.lower()
        if suffix not in (".jpg", ".jpeg", ".png", ".pdf"):
            continue

        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        temp_images: list[str] = []

        try:
            content = await file.read()
            with open(tmp_path, "wb") as f:
                f.write(content)

            if suffix == ".pdf":
                temp_images = pdf_to_images(tmp_path)
                image_paths = temp_images
            else:
                image_paths = [tmp_path]

            for page_idx, image_path in enumerate(image_paths):
                result = _process_single_image(image_path)
                if "error" in result:
                    continue

                if len(image_paths) > 1:
                    name = f"{file.filename} (Seite {page_idx + 1})"
                else:
                    name = file.filename

                result["filename"] = name
                result["image_mime"] = (
                    "image/png" if suffix == ".pdf"
                    else f"image/{suffix.lstrip('.')}"
                )
                page_results.append(result)
                filenames.append(name)

        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            if temp_images:
                cleanup_temp_images(temp_images)

    if not page_results:
        return JSONResponse(
            status_code=400,
            content={"error": "Keine gültigen Dateien verarbeitet."},
        )

    # --- Merge pages into one combined result ---
    combined = _merge_page_results(page_results)
    combined["filenames"] = filenames
    combined["page_count"] = len(page_results)

    # Attach page previews (image + filename per page)
    combined["pages"] = [
        {
            "filename": pr["filename"],
            "image_base64": pr.get("image_base64", ""),
            "image_mime": pr.get("image_mime", "image/jpeg"),
            "ocr_word_count": pr.get("ocr_word_count", 0),
        }
        for pr in page_results
    ]

    return JSONResponse(content=combined)


def _merge_page_results(page_results: list[dict]) -> dict:
    """Merge per-page results into one combined Spendenbescheinigung result.

    - Classification: page with highest confidence wins.
    - Fields: for each field_key, take the version with the best status/confidence.
    - Re-run completeness validation on the merged fields.
    """
    # Best classification
    best_class_page = max(
        page_results,
        key=lambda r: r.get("classification", {}).get("confidence", 0),
    )
    classification = best_class_page["classification"]

    # Merge fields: collect best result per field_key across all pages
    field_map: dict[str, dict] = {}
    status_rank = {"found": 2, "uncertain": 1, "missing": 0}

    total_ocr_words = 0
    for pr in page_results:
        total_ocr_words += pr.get("ocr_word_count", 0)
        for field in pr.get("fields", []):
            key = field["field_key"]
            existing = field_map.get(key)
            if existing is None:
                field_map[key] = field
            else:
                # Keep the one with better status, then higher confidence
                new_rank = status_rank.get(field["status"], 0)
                old_rank = status_rank.get(existing["status"], 0)
                if new_rank > old_rank or (
                    new_rank == old_rank and field["confidence"] > existing["confidence"]
                ):
                    field_map[key] = field

    merged_fields = list(field_map.values())

    # Re-validate completeness on merged fields
    from backend.completeness_validator import validate_completeness
    from backend.models import ExtractedField, FormClassification

    classification_obj = FormClassification(**classification)
    field_objs = [ExtractedField(**f) for f in merged_fields]
    result = validate_completeness(field_objs, classification_obj)

    response = result.model_dump()
    response["ocr_word_count"] = total_ocr_words
    return response


def _process_single_image(image_path: str) -> dict:
    """Run the full OCR → classify → extract → validate pipeline on one image."""
    words = run_ocr(
        image_path,
        easyocr_reader=easyocr_reader,
        rapidocr_engine=rapidocr_engine,
    )

    for w in words:
        w["word_score"] = word_validator.score(w["text"], w.get("confidence", 0.5))

    img = cv2.imread(image_path)
    if img is None:
        return {"error": "Bild konnte nicht geladen werden."}
    img_height, img_width = img.shape[:2]

    classification = classify_form(words, img_height)
    fields = extract_fields(words, classification, image_path, img_height, img_width)
    result = validate_completeness(fields, classification)

    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")

    response = result.model_dump()
    response["image_base64"] = image_b64
    response["ocr_word_count"] = len(words)
    return response


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
