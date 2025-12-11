import base64
import io
import os
from typing import Optional

import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

# Model id can be overridden at runtime; default is set in Dockerfile
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-VL-8B-Instruct")

_processor = None
_model = None


def load_model():
    """Lazily load processor and model onto available device."""
    global _processor, _model
    if _processor is not None and _model is not None:
        return _processor, _model

    _processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    _model = AutoModelForVision2Seq.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    _model.eval()
    return _processor, _model


def _read_image(image_base64: Optional[str], image_url: Optional[str]) -> Image.Image:
    if image_base64:
        data = base64.b64decode(image_base64)
        return Image.open(io.BytesIO(data)).convert("RGB")
    if image_url:
        import requests

        resp = requests.get(image_url, timeout=10)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
    raise ValueError("Either image_base64 or image_url must be provided.")


@torch.inference_mode()
def infer(prompt: str, image_base64: Optional[str] = None, image_url: Optional[str] = None) -> str:
    processor, model = load_model()
    image = _read_image(image_base64, image_url)
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.2,
        top_p=0.9,
    )
    return processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()
