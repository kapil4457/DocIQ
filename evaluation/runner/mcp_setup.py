"""MCP eval setup: starts the local mock MCP server, configures the eval
org admin's MCP config to point at it (loopback exemption), and enables
MCP usage. Run:  python -m runner.mcp_setup [--disable]"""

from __future__ import annotations

import subprocess
import sys
import time

import httpx

from adapters import backend_client as api
from config import get_eval_config

CONF = get_eval_config()
PORT = 8971
MCP_URL = f"http://127.0.0.1:{PORT}/mcp"


def _mcp_server_up() -> bool:
    try:
        res = httpx.post(MCP_URL, json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                        "params": {"protocolVersion": "2025-03-26",
                                                   "capabilities": {},
                                                   "clientInfo": {"name": "eval-probe", "version": "1"}}},
                         timeout=5)
        return res.status_code == 200
    except Exception:
        return False


def main():
    disable = "--disable" in sys.argv
    org = api.get_eval_org()
    token = api._login(org.email, org.password)

    if disable:
        res = httpx.put(f"{CONF.api_base}/user/mcp/enabled",
                        headers={"Authorization": f"Bearer {token}"},
                        json={"enabled": False}, timeout=30)
        print("MCP disabled:", res.status_code == 200)
        return

    if not _mcp_server_up():
        print(f"starting mock MCP server on port {PORT}...")
        subprocess.Popen([sys.executable, "-m", "adapters.mcp_mock_server", str(PORT)],
                         cwd=str(CONF.root))
        for _ in range(20):
            time.sleep(0.5)
            if _mcp_server_up():
                break
        else:
            raise RuntimeError("mock MCP server did not start")

    res = httpx.put(f"{CONF.api_base}/user/mcp/config",
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                    json={"config": {"mcpServers": {"eval_mock": {"url": MCP_URL, "transport": "http"}}}},
                    timeout=30)
    print("mcp config saved:", res.status_code)
    res = httpx.put(f"{CONF.api_base}/user/mcp/enabled",
                    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                    json={"enabled": True}, timeout=30)
    print("mcp enabled:", res.status_code)
    print("next: set EVAL_ENABLE_MCP_CASES=1 and run the mcp_tools suite")


if __name__ == "__main__":
    main()
