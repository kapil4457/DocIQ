"""LangSmith adapter (optional, Phase 4, off by default).

When EVAL_LANGSMITH_ENABLED=true and LANGSMITH_API_KEY is set, exports one
run per case (inputs, outputs, metadata: suite/case id/mode/scores) so the
team can inspect traces in the LangSmith UI and mirror datasets there.
The evaluation pipeline never depends on this module."""

from __future__ import annotations

from config import get_eval_config

CONF = get_eval_config()


def enabled() -> bool:
    if not CONF.langsmith_enabled:
        return False
    import os
    return bool(os.getenv("LANGSMITH_API_KEY"))


def export_case(case: dict, result: dict) -> bool:
    """Best-effort export of one evaluated case. Returns False on any
    failure — observability must never break the run."""
    if not enabled():
        return False
    try:
        from langsmith import Client
        client = Client()  # reads LANGSMITH_API_KEY / project from env
        client.create_run(
            name=f"{case.get('suite', 'suite')}::{case.get('id', 'case')}",
            run_type="chain",
            inputs={"input": case.get("flow", {}).get("input"), "case": case.get("id")},
            outputs={
                "answer": (result.get("payload") or {}).get("assistant", {}).get("content", ""),
                "scores": result.get("scores", []),
                "status": result.get("status"),
                "failure_type": result.get("failure_type"),
            },
            tags=[case.get("suite", ""), case.get("mode", "live")],
            metadata={"dataset_version": result.get("run_meta", {}).get("dataset_version"),
                      "commit_sha": result.get("run_meta", {}).get("commit_sha")},
        )
        return True
    except Exception:
        return False
