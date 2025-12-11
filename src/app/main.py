from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import model as qwen

app = FastAPI(title="Qwen-3 VL 8B Service", version="0.1.0")


class InferenceRequest(BaseModel):
    prompt: str = Field(..., description="User prompt/instructions")
    image_base64: Optional[str] = Field(None, description="Base64-encoded image content")
    image_url: Optional[str] = Field(None, description="Remote image URL (https)")


class InferenceResponse(BaseModel):
    output: str


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/infer", response_model=InferenceResponse)
def infer(req: InferenceRequest):
    if not req.image_base64 and not req.image_url:
        raise HTTPException(status_code=400, detail="Provide image_base64 or image_url")
    try:
        text = qwen.infer(req.prompt, req.image_base64, req.image_url)
        return InferenceResponse(output=text)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(exc))
