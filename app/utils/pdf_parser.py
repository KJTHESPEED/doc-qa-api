import io
from pypdf import PdfReader
from fastapi import HTTPException


def extract_text_from_pdf(file_bytes: bytes, max_chars: int = 50000) -> str:
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text = [page.extract_text() or "" for page in reader.pages]
        full_text = "\n".join(pages_text).strip()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {str(e)}")

    if not full_text:
        raise HTTPException(
            status_code=400,
            detail="No readable text found in PDF (scanned/image-only PDFs are not supported)."
        )

    return full_text[:max_chars]