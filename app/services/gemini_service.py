import asyncio
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from fastapi import HTTPException

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.6-flash")

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY is missing in environment variables.")

client = genai.Client(api_key=API_KEY)

SYSTEM_PROMPT = (
    "You are a precise document assistant. Answer the user's question using ONLY "
    "the provided document context. If the answer is not in the document, say: "
    "'I could not find that information in the provided document.'"
)

RETRYABLE_CODES = {429, 500, 503, 504}


def _is_retryable(error: Exception) -> bool:
    code = getattr(error, "code", None)
    if code in RETRYABLE_CODES:
        return True
    msg = str(error).upper()
    return any(token in msg for token in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))


async def _call_model_with_retry(
    model_id: str,
    prompt: str,
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> str:
    last_error = None

    for attempt in range(max_retries):
        try:
            response = await client.aio.models.generate_content(
                model=model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                ),
            )
            return (response.text or "").strip()
        except Exception as e:
            last_error = e
            if not _is_retryable(e) or attempt == max_retries - 1:
                raise
            delay = base_delay * (2 ** attempt)  # 1s, 2s, 4s
            await asyncio.sleep(delay)

    raise last_error


async def generate_answer(context: str, question: str) -> tuple[str, str]:
    prompt = f"Document:\n{context}\n\nQuestion:\n{question}"
    models_to_try = [PRIMARY_MODEL]
    if FALLBACK_MODEL and FALLBACK_MODEL != PRIMARY_MODEL:
        models_to_try.append(FALLBACK_MODEL)

    last_error = None
    for model_id in models_to_try:
        try:
            answer = await _call_model_with_retry(model_id, prompt)
            return answer, model_id
        except Exception as e:
            last_error = e
            if not _is_retryable(e):
                break

    raise HTTPException(status_code=502, detail=f"LLM service error: {str(last_error)}")