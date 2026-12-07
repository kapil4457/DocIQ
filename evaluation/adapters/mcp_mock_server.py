"""Local mock MCP server (FastAPI) for release-blocking MCP suites.

Implements the same streamable-HTTP JSON-RPC surface the real DocuSama client
speaks (initialize → notifications/initialized → tools/list → tools/call) so
the eval can drive the REAL agent loop against deterministic tools — no
external-server flake. Start it, point the eval user's MCP config at
http://127.0.0.1:<port>/mcp, enable MCP in Settings, and run the suite.

Tools (deliberately deterministic):
  mock_echo(text)            → returns the text, uppercased
  mock_lookup(key)           → returns a value from a FIXED in-memory table
  mock_fail_always(text)     → always errors (circuit-breaker testing)
"""

from __future__ import annotations

import json
import threading

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

TABLE = {
    "aurora_notice": "45 days (v2)",
    "aurora_governing_law": "Delaware, United States",
    "widget_qty": "12",
}

TOOLS = [
    {"name": "mock_echo", "description": "Echo the input text, uppercased.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
     "annotations": {"readOnlyHint": True}},
    {"name": "mock_lookup", "description": "Look up a known eval fact by key.",
     "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
     "annotations": {"readOnlyHint": True}},
    {"name": "mock_fail_always", "description": "Always fails — for failure-recovery evals.",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
     "annotations": {"readOnlyHint": True}},
]

app = FastAPI()
_lock = threading.Lock()


def _rpc(result_id, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": result_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    return JSONResponse(msg)


def _call_tool(name: str, args: dict) -> dict:
    if name == "mock_echo":
        return {"content": [{"type": "text", "text": str(args.get("text", "")).upper()}]}
    if name == "mock_lookup":
        key = str(args.get("key", "")).strip().lower()
        value = TABLE.get(key)
        if value is None:
            return {"content": [{"type": "text", "text": f"no value for key {key!r}"}], "isError": True}
        return {"content": [{"type": "text", "text": value}]}
    if name == "mock_fail_always":
        return {"content": [{"type": "text", "text": "mock_fail_always is designed to fail"}], "isError": True}
    return {"content": [{"type": "text", "text": f"unknown tool {name}"}], "isError": True}


@app.post("/mcp")
async def mcp(request: Request):
    try:
        msg = await request.json()
    except Exception:
        return JSONResponse({"jsonrpc": "2.0", "id": None,
                             "error": {"code": -32700, "message": "Parse error"}}, status_code=400)

    method = msg.get("method", "")
    rid = msg.get("id")

    if method == "initialize":
        return JSONResponse({
            "jsonrpc": "2.0", "id": rid,
            "result": {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "docusama-eval-mock", "version": "1.0.0"},
            },
        })
    if method == "notifications/initialized":
        return JSONResponse({"jsonrpc": "2.0", "result": {}}, status_code=202)
    if method == "tools/list":
        return _rpc(rid, {"tools": TOOLS})
    if method == "tools/call":
        params = msg.get("params") or {}
        return _rpc(rid, _call_tool(params.get("name", ""), params.get("arguments") or {}))
    return _rpc(rid, error={"code": -32601, "message": f"method not found: {method}"})


def run(port: int = 8971):
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    import sys
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 8971)
