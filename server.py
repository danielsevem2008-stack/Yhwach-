import os
import secrets

import httpx
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI()

API_KEY = os.environ["OPENROUTER_API_KEY"]
HUMAN_TOKEN = os.environ["HUMAN_TOKEN"]  # fail at startup if missing

ALLOWED_MODELS = {"openai/gpt-4o-mini", "anthropic/claude-haiku-4.5"}


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=8000)
    model: str = "openai/gpt-4o-mini"


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/chat")
async def chat(req: ChatRequest, x_human_token: str | None = Header(default=None)):
    if not x_human_token or not secrets.compare_digest(x_human_token, HUMAN_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid human token")
    if req.model not in ALLOWED_MODELS:
        raise HTTPException(status_code=400, detail="Model not allowed")

    payload = {
        "model": req.model,
        "messages": [{"role": "user", "content": req.prompt}],
    }
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {API_KEY}"},
            )
            r.raise_for_status()
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Upstream timeout")
    except httpx.HTTPError:
        raise HTTPException(status_code=502, detail="Upstream error")

    data = r.json()
    return {"content": data["choices"][0]["message"]["content"], "model": data.get("model")}
