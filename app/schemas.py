from pydantic import BaseModel, Field


class TextQARequest(BaseModel):
    context: str = Field(
        ...,
        min_length=20,
        max_length=50000,
        description="The document text or passage to query."
    )
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="The question to answer based on the context."
    )


class QAResponse(BaseModel):
    question: str
    answer: str
    model_used: str