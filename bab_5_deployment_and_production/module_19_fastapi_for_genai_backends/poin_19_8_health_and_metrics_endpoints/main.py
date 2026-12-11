# poin_19_8_health_and_metrics_endpoints/main.py
from fastapi import FastAPI
from health import router
import time

app = FastAPI(title="Health and Metrics Test")
app.state.start_time = time.time()
app.state.requests_total = 0
app.state.requests_errored = 0
app.state.tokens_total = 0

app.include_router(router)
