import time
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check(req: Request):
    uptime_s = round(time.time() - req.app.state.start_time, 1)
    checks = {}

    try:
        await req.app.state.openai.models.list()
        checks["openrouter"] = "ok"
    except Exception as exc:
        checks["openrouter"] = f"error: {type(exc).__name__}"

    all_ok = all(v == "ok" for v in checks.values())
    status_code = 200 if all_ok else 503

    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ok" if all_ok else "degraded",
            "uptime_seconds": uptime_s,
            "checks": checks,
        },
    )
