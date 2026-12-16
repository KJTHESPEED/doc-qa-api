from fastapi.responses import RedirectResponse

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from app.schemas import TextQARequest, QAResponse
from app.services.gemini_service import generate_answer
from app.utils.pdf_parser import extract_text_from_pdf

app = FastAPI(
    title="AI Document Q&A API",
    description="Async REST API for querying text and PDF documents using Google Gemini.",
    version="1.0.0",
)



@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")




@app.get("/health", tags=["System"])
async def health_check():
    return {"status": "healthy"}


@app.post("/api/v1/ask", response_model=QAResponse, tags=["Q&A"])
async def ask_from_text(payload: TextQARequest):
    answer, model_used = await generate_answer(
        context=payload.context,
        question=payload.question,
    )
    return QAResponse(
        question=payload.question,
        answer=answer,
        model_used=model_used,
    )


@app.post("/api/v1/ask-pdf", response_model=QAResponse, tags=["Q&A"])
async def ask_from_pdf(
    file: UploadFile = File(..., description="PDF file (max 5MB)"),
    question: str = Form(..., min_length=3, max_length=500),
):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    file_bytes = await file.read()
    if len(file_bytes) > 5 * 1024 * 1024:  # 5 MB limit
        raise HTTPException(status_code=413, detail="File size exceeds 5MB limit.")

    extracted_text = extract_text_from_pdf(file_bytes)
    answer, model_used = await generate_answer(
        context=extracted_text,
        question=question,
    )
    return QAResponse(
        question=question,
        answer=answer,
        model_used=model_used,
    )