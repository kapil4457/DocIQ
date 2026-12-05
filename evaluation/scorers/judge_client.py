"""Minimal judge client (OpenAI-format chat completions over httpx).

The judge is a separate model from the database-configured RAG gateway. Used by
scorers where judgment is genuinely subjective (correctness vs gold, citation
support, no-invented-changes). All judge usage is cost-tracked."""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx

from config import get_eval_config

CONF = get_eval_config()


@dataclass
class JudgeResult:
    score: float          # 0..1
    reasoning: str
    raw: str


class JudgeClient:
    def __init__(self):
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def available(self) -> bool:
        return bool(CONF.judge_api_key)

    def _complete(self, system: str, user: str, max_tokens: int = 512) -> str:
        if not self.available:
            raise RuntimeError("EVAL_JUDGE_API_KEY not configured")
        payload = {
            "model": CONF.judge_model,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        res = httpx.post(
            f"{CONF.judge_base_url.rstrip('/')}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {CONF.judge_api_key}"},
            timeout=120,
        )
        self.calls += 1
        if res.status_code != 200:
            raise RuntimeError(f"judge call failed: HTTP {res.status_code}: {res.text[:200]}")
        body = res.json()
        usage = body.get("usage") or {}
        self.prompt_tokens += usage.get("prompt_tokens") or 0
        self.completion_tokens += usage.get("completion_tokens") or 0
        msg = body["choices"][0]["message"]
        return msg.get("content") or ""

    def score(self, system: str, user: str) -> JudgeResult:
        """Judge prompt must return STRICT JSON: {"score": 0..1, "reasoning": "..."}."""
        raw = self._complete(system, user)
        try:
            # tolerate fenced JSON
            text = raw.strip()
            if text.startswith("```"):
                text = text.split("```")[1].lstrip("json").strip()
            parsed = json.loads(text)
            score = max(0.0, min(1.0, float(parsed.get("score", 0.0))))
            return JudgeResult(score=score, reasoning=str(parsed.get("reasoning", ""))[:400], raw=raw[:800])
        except Exception:
            return JudgeResult(score=0.0, reasoning=f"unparseable judge output: {raw[:200]}", raw=raw[:800])

    def usage(self) -> dict:
        return {"judge_calls": self.calls, "judge_prompt_tokens": self.prompt_tokens,
                "judge_completion_tokens": self.completion_tokens}

    def langchain_callbacks(self) -> list:
        """Callback handlers that route langchain-backed scorers (ragas)
        through THIS client's counters, so their usage lands in the same
        per-case judge accounting the budget enforces on."""
        try:
            from langchain_core.callbacks import BaseCallbackHandler
        except Exception:  # langchain not installed — ragas can't run anyway
            return []

        class _UsageHandler(BaseCallbackHandler):
            def __init__(self, client: "JudgeClient"):
                self.client = client

            def on_llm_end(self, response, **kwargs):
                usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
                self.client.calls += 1
                self.client.prompt_tokens += usage.get("prompt_tokens") or 0
                self.client.completion_tokens += usage.get("completion_tokens") or 0

        return [_UsageHandler(self)]
