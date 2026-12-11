# poin_19_8_health_and_metrics_endpoints/health.py
from fastapi import APIRouter, Request
from pydantic import BaseModel
from openai import AsyncOpenAI
from dotenv import load_dotenv
import time, os

load_dotenv()

router = APIRouter()

class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str
    checks: dict

@router.get("/health", response_model=HealthResponse)
async def health(req: Request) -> HealthResponse:
    start_time = getattr(req.app.state, "start_time", time.time())
    uptime = round(time.time() - start_time, 1)

    # Run dependency checks
    checks: dict = {}

    # Check OpenRouter reachability (menyesuaikan .env OpenRouter dari phase sebelumnya)
    try:
        client = AsyncOpenAI(
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        )
        await client.models.list()
        await client.close()
        checks["openrouter"] = "ok"
    except Exception as e:
        checks["openrouter"] = f"error: {e}"

    return HealthResponse(
        status="ok" if all(v == "ok" for v in checks.values()) else "degraded",
        uptime_s=uptime,
        version=os.environ.get("APP_VERSION", "1.0.0"),
        checks=checks,
    )

@router.get("/metrics")
async def metrics(req: Request) -> dict:
    """
    Basic Prometheus-compatible metrics endpoint.
    For production use the prometheus-fastapi-instrumentator library.
    """
    start_time = getattr(req.app.state, "start_time", time.time())
    return {
        "uptime_seconds": round(time.time() - start_time, 1),
        "requests_total": getattr(req.app.state, "requests_total", 0),
        "requests_errored": getattr(req.app.state, "requests_errored", 0),
        "tokens_total": getattr(req.app.state, "tokens_total", 0),
    }
