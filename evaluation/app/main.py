"""Optional FastAPI service for programmatic evaluation triggers (Phase 4+).
Deferred by design — the CLI is the primary interface. Kept minimal."""

from __future__ import annotations

from fastapi import FastAPI

from config import get_eval_config

CONF = get_eval_config()

app = FastAPI(title="DocuSama Evaluation Service", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "healthy", "service": "evaluation"}


@app.post("/runs/{suite}")
def trigger_run(suite: str, mode: str = "live", limit: int | None = None):
    """Trigger one suite run. Blocking by design for now — the async job
    queue is a Phase 4+ upgrade when runs outgrow a single request."""
    from runner.engine import run_suite
    report = run_suite(suite, mode=mode, limit=limit)
    return {"suite": suite, "mode": mode, "summary": report.get("summary", {})}
