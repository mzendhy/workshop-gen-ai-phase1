# src/middleware/logging.py
import logging, json, time, sys, uuid
from fastapi import Request, Response
from typing import Callable, Any

class JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON for log aggregators (Datadog, CloudWatch, etc.)."""
    def format(self, record: logging.LogRecord) -> str:
        base: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            base["exception"] = self.formatException(record.exc_info)

        # Merge any extra fields passed via extra={}
        skip = {
            "msg", "args", "levelname", "levelno", "pathname", "filename",
            "module", "exc_info", "exc_text", "stack_info", "lineno",
            "funcName", "created", "msecs", "relativeCreated", "thread",
            "threadName", "processName", "process", "name", "message", "taskName",
        }
        for k, v in record.__dict__.items():
            if k not in skip:
                base[k] = v
        return json.dumps(base)

def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers = []
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

log = logging.getLogger("ai_backend")

# Attach as middleware
async def log_requests(request: Request, call_next: Callable) -> Response:
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()
    log.info(
        "Request started",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
        },
    )
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    log.info(
        "Request completed",
        extra={
            "request_id": request_id,
            "status_code": response.status_code,
            "latency_ms": elapsed,
        },
    )
    return response

# ── Tambahan untuk testing agar muncul output saat dijalankan ──
if __name__ == "__main__":
    import asyncio
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    configure_logging("INFO")

    app = FastAPI()
    app.middleware("http")(log_requests)

    @app.get("/test")
    async def test_endpoint():
        return {"status": "ok"}

    client = TestClient(app)
    res = client.get("/test")
    print("Response:", res.json())
