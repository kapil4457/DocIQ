"""Scripted baseline scenarios reproducing the recorded turn shapes
(the end-to-end flow map and call-count findings).

They intentionally preserve the pre-optimization shapes below so later work
can prove call-count improvements against a fixed, reproducible baseline.

Each function reproduces ONE recorded turn shape DB-free, using the telemetry
harness with scripted gateways, so the provider-attempt / token / resource
amplification documented for each shape is captured as a REPRODUCIBLE trace:

  scenario          | shape reproduced
  ------------------+-----------------------------------------------------------
  document_only     | router completion + cache-probe embed + answer generation
  follow_up         | router + answer generation (history context)
  compound          | router + baseline subquery extraction + N subquery
                    | (embed+draft) + synthesis
  mcp               | MCP discovery (client open/close) + agent plan + final
  hybrid            | agent plan with document search + MCP tool + final
  version_diff      | per-item embedding loop (one provider call per text)
  cache_hit         | exact cache hit still pays the probe embedding first
  cancellation      | mid-turn GatewayCancelled, recorded and propagated
  provider_failure  | the REAL complete_with_resilience retry/fallback chain

Stage names follow the recorded end-to-end flow map. Call-count
assertions live in ``test_baseline_scenarios.py``; see
``tests/characterization/README.md`` for attaching the same recorder to the
live PolicyGateway / McpServerClient under ``RUN_DB_TESTS=1``.
"""

from __future__ import annotations

import time

from services.ai.gateways.base import (
    GatewayCancelled,
    GatewayError,
    GenerationResult,
)
from services.ai.gateway.resilience import complete_with_resilience

from .telemetry import (
    EmbeddingRecorder,
    ProviderAttempt,
    RecordingGateway,
    ScriptedGateway,
    TurnTelemetry,
    TurnTrace,
)


def _result(text: str = "ok", *, model: str = "test-model", prompt: int = 900,
            completion: int = 180, tool_calls: list | None = None) -> GenerationResult:
    return GenerationResult(
        text=text, model=model, provider="scripted",
        prompt_tokens=prompt, completion_tokens=completion,
        tool_calls=tool_calls,
    )


def _embed_fn(texts):
    if isinstance(texts, str):
        return [[0.1, 0.2, 0.3, 0.4]]
    return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def _base_kwargs(task: str) -> dict:
    return {
        "system": "system",
        "messages": [{"role": "user", "content": "q"}],
        "max_tokens": 512,
        "temperature": 0.2,
        "timeout": 30.0,
        "model": None,
        "task": task,
    }


def document_only() -> TurnTrace:
    """Simple document QA pipeline turn: 2 logical completions + 1 probe
    embedding (router → embed → generate)."""
    tel = TurnTelemetry("document_only")
    gw = RecordingGateway(
        ScriptedGateway([_result("route", prompt=340, completion=60),
                         _result("the notice period is 30 days")]),
        tel,
    )
    with tel.stage("router"):
        gw.complete(**_base_kwargs("routing"))
    with tel.stage("embed.cache_probe"):
        EmbeddingRecorder(_embed_fn, tel)("what is the notice period")
    with tel.stage("persist.query"):
        tel.record_db_session_opened()
    with tel.stage("answer.generate"):
        gw.complete(**_base_kwargs("generation"))
    return tel.snapshot()


def follow_up() -> TurnTrace:
    """Follow-up question with history context: same 2 completions; the
    optional older-history summary call is NOT part of this shape."""
    tel = TurnTelemetry("follow_up")
    gw = RecordingGateway(
        ScriptedGateway([_result("route: follow-up", prompt=360, completion=60),
                         _result("it is 30 days, as discussed")]),
        tel,
    )
    with tel.stage("router"):
        gw.complete(**_base_kwargs("routing"))
    with tel.stage("embed.cache_probe"):
        EmbeddingRecorder(_embed_fn, tel)("and the notice period?")
    with tel.stage("answer.generate"):
        gw.complete(**_base_kwargs("generation"))
    return tel.snapshot()


def compound() -> TurnTrace:
    """Compound pipeline turn (recorded baseline): 1 router + 1 separate
    subquery-extraction completion + N=3 sequential subquery (embed → draft)
    pairs + 1 synthesis = N+3 = 6 logical completions and 4 embedding calls
    (probe + one per subquery)."""
    tel = TurnTelemetry("compound")
    outcomes = [
        _result("route: compound", prompt=340, completion=60),
        _result('["sub1?", "sub2?", "sub3?"]', prompt=300, completion=80),
    ]
    outcomes += [_result(f"draft {i}", prompt=1100, completion=240) for i in (1, 2, 3)]
    outcomes += [_result("merged answer", prompt=2400, completion=380)]
    gw = RecordingGateway(ScriptedGateway(outcomes), tel)
    with tel.stage("router"):
        gw.complete(**_base_kwargs("routing"))
    with tel.stage("embed.cache_probe"):
        EmbeddingRecorder(_embed_fn, tel)("original compound question")
    with tel.stage("subqueries.extract"):
        gw.complete(**_base_kwargs("routing"))
    for i in (1, 2, 3):
        with tel.stage(f"subquery.{i}.embed"):
            EmbeddingRecorder(_embed_fn, tel)(f"sub{i}?")
        with tel.stage(f"subquery.{i}.draft"):
            gw.complete(**_base_kwargs("generation"))
    with tel.stage("answer.synthesis"):
        gw.complete(**_base_kwargs("generation"))
    return tel.snapshot()


def mcp() -> TurnTrace:
    """Agentic MCP turn: discovery (one MCP client opened AND closed in a
    try/finally), one planning completion selecting an MCP tool, one final
    completion."""
    tel = TurnTelemetry("mcp")
    gw = RecordingGateway(
        ScriptedGateway([
            _result("", tool_calls=[{"id": "c1", "function": {
                "name": "mcp_acme_get_pr", "arguments": "{}"}}]),
            _result("the MCP server reports PR #7 open"),
        ]),
        tel,
    )
    with tel.stage("mcp.discovery"):
        tel.record_mcp_client_opened()
        try:
            time.sleep(0)
        finally:
            tel.record_mcp_client_closed()
    with tel.stage("persist.query"):
        tel.record_db_session_opened()
    with tel.stage("agent.iteration.1"):
        gw.complete(**_base_kwargs("generation"), tools=[{"type": "function"}])
    with tel.stage("mcp.tool_call"):
        tel.record_db_session_opened()
    with tel.stage("agent.final"):
        gw.complete(**_base_kwargs("generation"))
    return tel.snapshot()


def hybrid() -> TurnTrace:
    """Hybrid document + MCP turn: agent plans two tool calls (one document
    search, one MCP tool), then a final grounded answer."""
    tel = TurnTelemetry("hybrid")
    gw = RecordingGateway(
        ScriptedGateway([
            _result("", tool_calls=[
                {"id": "c1", "function": {"name": "search_documents",
                                          "arguments": "{}"}},
                {"id": "c2", "function": {"name": "mcp_acme_get_pr",
                                          "arguments": "{}"}},
            ]),
            _result("combined answer with MCP context"),
        ]),
        tel,
    )
    with tel.stage("persist.query"):
        tel.record_db_session_opened()
    with tel.stage("agent.iteration.1"):
        gw.complete(**_base_kwargs("generation"), tools=[{"type": "function"}])
    with tel.stage("embed.search_documents"):
        EmbeddingRecorder(_embed_fn, tel)("search wording")
    with tel.stage("mcp.tool_call"):
        tel.record_mcp_client_closed()
    with tel.stage("agent.final"):
        gw.complete(**_base_kwargs("generation"))
    return tel.snapshot()


def version_diff() -> TurnTrace:
    """Version comparison turn: the agent passes a LIST to the
    embedding path but each item is embedded by its own provider call (up to
    800 sequential calls at the engine's 400+400 cap). Scripted with 8 unique
    texts to keep the baseline cheap: 8 embedding calls, 1 completion."""
    tel = TurnTelemetry("version_diff")
    gw = RecordingGateway(ScriptedGateway([_result("diff summary")]), tel)
    old_texts = [f"old clause {i}" for i in range(4)]
    new_texts = [f"new clause {i}" for i in range(4)]
    with tel.stage("diff.embed.old"):
        for text in old_texts:
            EmbeddingRecorder(_embed_fn, tel)(text)
    with tel.stage("diff.embed.new"):
        for text in new_texts:
            EmbeddingRecorder(_embed_fn, tel)(text)
    with tel.stage("agent.final"):
        gw.complete(**_base_kwargs("generation"))
    return tel.snapshot()


def cache_hit() -> TurnTrace:
    """Exact semantic-cache hit: zero completions, but the probe embedding is
    still paid BEFORE the exact lookup ('exact cache match still pays
    embedding first', orchestrator.py:1051-1068)."""
    tel = TurnTelemetry("cache_hit")
    with tel.stage("embed.cache_probe"):
        EmbeddingRecorder(_embed_fn, tel)("what is the notice period")
    with tel.stage("cache.lookup"):
        tel.record_db_session_opened()
    return tel.snapshot()


def cancellation() -> TurnTrace:
    """Caller disconnects mid-agent-loop: the in-flight completion raises
    GatewayCancelled, recorded as a cancelled attempt, nothing else runs."""
    tel = TurnTelemetry("cancellation")
    gw = RecordingGateway(
        ScriptedGateway([_result("plan", tool_calls=[]),
                         GatewayCancelled("cancelled by the caller")]),
        tel,
    )
    with tel.stage("agent.iteration.1"):
        gw.complete(**_base_kwargs("generation"))
    with tel.stage("agent.iteration.2"):
        try:
            gw.complete(**_base_kwargs("generation"))
        except GatewayCancelled:
            pass
    return tel.snapshot()


def provider_failure(task: str = "generation") -> TurnTrace:
    """Drives the REAL ``complete_with_resilience`` (services/ai/gateway/
    resilience.py) with a 3-candidate chain where every attempt fails with a
    retryable GatewayError, recording the provider-attempt amplification:

      generation → 3 candidates x (1 + RAG_GATEWAY_MAX_RETRIES=2) = 9 attempts
      light       → retries_override=0 → 3 attempts (1 per candidate)

    Set ``RAG_GATEWAY_RETRY_BASE_S=0`` before calling to keep the scripted
    backoff sleeps at zero.
    """
    tel = TurnTelemetry(f"provider_failure.{task}")
    chain = [{"model": f"model-{i}", "provider": f"provider-{i}"} for i in range(3)]
    retries_override = 0 if task == "light" else None

    def complete_call(candidate, model):
        started = time.perf_counter()
        tel.record_attempt(
            ProviderAttempt(
                stage=tel.current_stage,
                kind="completion",
                task=task,
                model=model,
                provider=candidate.get("provider", ""),
                status="error:GatewayError",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                detail="scripted transient failure",
            )
        )
        raise GatewayError(f"transient failure on {model}")

    with tel.stage("gateway.attempt_chain"):
        try:
            complete_with_resilience(
                task=task,
                build_gateway=lambda c: object(),
                complete_call=complete_call,
                chain=chain,
                retries_override=retries_override,
                deadline=None,
                on_fallback=None,
            )
        except GatewayError:
            pass  # all candidates exhausted — the terminal state
    return tel.snapshot()


SCENARIOS = {
    "document_only": document_only,
    "follow_up": follow_up,
    "compound": compound,
    "mcp": mcp,
    "hybrid": hybrid,
    "version_diff": version_diff,
    "cache_hit": cache_hit,
    "cancellation": cancellation,
    "provider_failure": provider_failure,
}
