import os
from datetime import date

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel

from app.snf.models import EvaluationResult
from app.snf.pipeline import evaluate as evaluate_document
from app.snf.rules import DEFAULT_AS_OF

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise RuntimeError("OPENAI_API_KEY is not set. Add it to your .env file.")

client = AsyncOpenAI()  # reads OPENAI_API_KEY from the environment
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

app = FastAPI(title="PAA Backend")


class ChatRequest(BaseModel):
    message: str
    system_prompt: str | None = None


class ChatResponse(BaseModel):
    reply: str
    model: str


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    messages.append({"role": "user", "content": req.message})

    try:
        completion = await client.chat.completions.create(model=MODEL, messages=messages)
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")

    return ChatResponse(reply=completion.choices[0].message.content or "", model=completion.model)


class EvaluateRequest(BaseModel):
    document: str
    as_of_date: date = DEFAULT_AS_OF


@app.post("/evaluate", response_model=EvaluationResult)
def evaluate(req: EvaluateRequest):
    """SNF coverage determination for one plaintext discharge summary (see docs/SPEC.md)."""
    if not req.document.strip():
        raise HTTPException(status_code=422, detail="document is empty")
    try:
        return evaluate_document(req.document, as_of=req.as_of_date)
    except OpenAIError as e:
        raise HTTPException(status_code=502, detail=f"OpenAI error: {e}")
