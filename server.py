import os
import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-3.5-flash-lite"]

app = FastAPI(title="FixItLive AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def serve_frontend():
    return FileResponse("index.html")

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "key_configured": bool(API_KEY and "PASTE_YOUR" not in API_KEY),
        "primary_model": PRIMARY_MODEL,
    }

@app.post("/api/gemini")
async def proxy_gemini(request: Request):
    """Protected server-side Gemini API proxy. Key never leaves the backend."""
    if not API_KEY or "PASTE_YOUR" in API_KEY:
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is not set in .env. Add your key and restart start.bat."
        )

    payload = await request.json()
    models = []
    for m in [PRIMARY_MODEL] + FALLBACK_MODELS:
        if m not in models:
            models.append(m)

    last_error = None
    async with httpx.AsyncClient(timeout=60.0) as client:
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={API_KEY}"
            try:
                resp = await client.post(url, json=payload)
                data = resp.json()
                if resp.status_code == 200 and "candidates" in data:
                    data["_used_model"] = model
                    return data
                last_error = data
            except Exception as e:
                last_error = {"error": str(e)}

    raise HTTPException(status_code=502, detail={"message": "Gemini API call failed", "details": last_error})
