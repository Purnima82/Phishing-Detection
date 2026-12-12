"""PhishGuard AI - FastAPI backend.

Run:  uvicorn api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio
import os
import time
import warnings
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import BASE_DIR, get_settings
from database import delete_all, get_history, get_stats, save_scan
from logging_config import get_logger, setup_logging
from predictor import ModelNotFoundError, Predictor, ScanTimeoutError
from url_utils import InvalidURLError

warnings.filterwarnings("ignore")
settings = get_settings()
setup_logging(settings.log_level)
log = get_logger("phishguard.api")


async def _keep_alive(url: str) -> None:
    """Optional: ping our own /health so free hosting tiers don't spin the service down."""
    await asyncio.sleep(60)
    async with httpx.AsyncClient(timeout=10) as client:
        while True:
            try:
                await client.get(url)
                log.debug("keep-alive ok")
            except httpx.HTTPError as exc:
                log.warning("keep-alive failed: %s", exc)
            await asyncio.sleep(600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = Predictor(settings)
    except ModelNotFoundError as exc:
        log.critical("%s", exc)
        raise
    task = asyncio.create_task(_keep_alive(settings.keep_alive_url)) if settings.keep_alive_url else None
    yield
    if task:
        task.cancel()


app = FastAPI(title="PhishGuard AI", version="3.0.0",
              description="Phishing website detection: XGBoost on URL/domain features.", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])


@app.middleware("http")
async def access_log(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code,
             (time.perf_counter() - start) * 1000)
    return response


# ── schemas ──────────────────────────────────────────────────────────────────
class ScanRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, examples=["https://example.com"])


class ModelInfo(BaseModel):
    name: str
    variant: str
    n_features: int


class Explanation(BaseModel):
    feature: str
    value: int
    contribution: float
    pushes_toward: str


class ScanResponse(BaseModel):
    url: str
    verdict: str
    risk_score: float
    ml_probability: float
    rule_boost: float
    features: dict
    safe: bool
    model: ModelInfo
    stubbed_features: list[str]
    explanations: list[Explanation]
    warnings: list[str]


# ── routes ───────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def root():
    html = BASE_DIR / "index.html"
    if html.exists():
        return FileResponse(html, media_type="text/html")
    return JSONResponse({"status": "PhishGuard AI running", "docs": "/docs"})


@app.post("/scan", response_model=ScanResponse)
def scan_url(req: ScanRequest, request: Request):
    try:
        result = request.app.state.predictor.scan(req.url)
    except InvalidURLError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except ScanTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from None
    except Exception:
        log.exception("Unhandled error while scanning %r", req.url[:200])
        raise HTTPException(status_code=500, detail="Internal error while scanning this URL") from None
    save_scan(result["url"], result["verdict"], result["risk_score"])
    return result


@app.get("/model-info")
def model_info(request: Request):
    p = request.app.state.predictor
    return {"model": p.model_name, "variant": p.variant, "features": p.features,
            "trained_at": p.trained_at, "metrics": p.metrics["best_test"],
            "split": p.metrics["split"]}


@app.get("/history")
def history(limit: int = 100):
    return get_history(max(1, min(limit, 500)))


@app.get("/stats")
def stats():
    return get_stats()


@app.delete("/history")
def clear_history(x_admin_token: str | None = Header(default=None)):
    if not settings.admin_token or x_admin_token != settings.admin_token:
        raise HTTPException(status_code=403, detail="Clearing history requires a valid admin token")
    delete_all()
    return {"status": "cleared"}


@app.get("/health")
def health(request: Request):
    p = request.app.state.predictor
    return {"status": "ok", "model": p.model_name, "variant": p.variant}


static_dir = BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=True)
