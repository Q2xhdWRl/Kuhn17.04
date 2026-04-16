"""Convert PDF files to images for OCR processing using PyMuPDF."""

import os
import tempfile

import fitz  # PyMuPDF


def pdf_to_images(pdf_path: str, dpi: int = 300) -> list[str]:
    """Convert each page of a PDF to a temporary PNG image.

    Returns a list of temporary file paths (one per page).
    Caller is responsible for cleaning up the temp files.
    """
    doc = fitz.open(pdf_path)
    image_paths: list[str] = []

    zoom = dpi / 72  # 72 is the default PDF resolution
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=matrix)

        # On Windows, NamedTemporaryFile keeps the file locked.
        # Use mkstemp instead to get a path we can write to freely.
        fd, tmp_path = tempfile.mkstemp(suffix=f"_page{page_num + 1}.png")
        os.close(fd)  # Close the file descriptor so PyMuPDF can write
        pix.save(tmp_path)
        image_paths.append(tmp_path)

    doc.close()
    return image_paths


def cleanup_temp_images(image_paths: list[str]) -> None:
    """Remove temporary image files created by pdf_to_images."""
    for path in image_paths:
        try:
            os.unlink(path)
        except OSError:
            pass
