"""HTTP client for DocuSama under test — the eval service talks to the backend
exactly like a real client (API-only boundary). Handles auth bootstrap
(super admin → eval org), per-case workspace isolation, document upload +
ingestion preflight, conversations and SSE-aware message sending."""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from config import get_eval_config

CONF = get_eval_config()


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class EvalOrg:
    """The eval org's admin credentials (persisted in the state file)."""

    def __init__(self, org_id: str, email: str, password: str):
        self.org_id = org_id
        self.email = email
        self.password = password


def _api() -> httpx.Client:
    return httpx.Client(base_url=CONF.api_base, timeout=CONF.timeout)


def _post(path: str, token: str | None = None, **kwargs) -> httpx.Response:
    headers = kwargs.pop("headers", {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with _api() as client:
        return client.post(path, headers=headers, **kwargs)


def _get(path: str, token: str | None = None, **kwargs) -> httpx.Response:
    headers = kwargs.pop("headers", {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with _api() as client:
        return client.get(path, headers=headers, **kwargs)


def _delete(path: str, token: str, **kwargs) -> httpx.Response:
    with _api() as client:
        return client.delete(path, headers={"Authorization": f"Bearer {token}"}, **kwargs)


def _detail(res: httpx.Response) -> str:
    try:
        body = res.json()
        d = body.get("detail", body.get("message", ""))
        return str(d) if d else res.text[:200]
    except Exception:
        return res.text[:200]


# --- auth bootstrap -----------------------------------------------------------

def _load_state() -> dict:
    p = Path(CONF.state_file)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def _save_state(state: dict) -> None:
    Path(CONF.state_file).write_text(json.dumps(state, indent=2))


def _super_admin_token() -> str:
    if CONF.api_token:
        return CONF.api_token
    if not (CONF.super_admin_email and CONF.super_admin_password):
        raise RuntimeError(
            "Set EVAL_API_TOKEN (a pre-minted super-admin access token) or "
            "EVAL_SUPER_ADMIN_EMAIL + EVAL_SUPER_ADMIN_PASSWORD"
        )
    res = _post("/user/login", json={"email": CONF.super_admin_email, "password": CONF.super_admin_password})
    if res.status_code != 200:
        raise ApiError(res.status_code, f"super-admin login failed: {_detail(res)}")
    return res.json()["accessToken"]


def _login(email: str, password: str) -> str:
    res = _post("/user/login", json={"email": email, "password": password})
    if res.status_code != 200:
        raise ApiError(res.status_code, f"login failed for {email}: {_detail(res)}")
    return res.json()["accessToken"]


def get_eval_org() -> EvalOrg:
    """Bootstrap: create (or reuse) the eval org and return its admin creds.
    Reuses .eval_state.json when present; otherwise creates a uniquely-named
    org via the super admin and persists the returned admin credentials."""
    state = _load_state()
    if state.get("org_id") and state.get("email") and state.get("password"):
        try:
            _login(state["email"], state["password"])  # creds still valid?
            return EvalOrg(state["org_id"], state["email"], state["password"])
        except Exception:
            pass  # stale — create a fresh org

    sa_token = _super_admin_token()
    org_name = f"_eval-{uuid.uuid4().hex[:8]}"
    res = _post("/organization/create", token=sa_token, json={
        "name": org_name,
        "supportEmail": f"{org_name}@docusama-eval.com",
    })
    if res.status_code != 200:
        raise ApiError(res.status_code, f"org creation failed: {_detail(res)}")
    body = res.json()
    org = EvalOrg(
        org_id=str(body["organizationId"]),
        email=body["orgSuperAdminEmail"],
        password=body["tempPassword"],
    )
    _save_state({"org_id": org.org_id, "email": org.email, "password": org.password,
                 "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ")})
    return org


# --- workspaces (per-case isolation) -------------------------------------------

def create_workspace(token: str, org_id: str, name: str) -> str:
    res = _post("/workspace/create", token=token, json={"name": name, "organizationId": org_id})
    if res.status_code != 200:
        raise ApiError(res.status_code, f"workspace creation failed: {_detail(res)}")
    return str(res.json()["id"])


def delete_workspace(token: str, workspace_id: str) -> bool:
    res = _delete(f"/workspace/{workspace_id}", token)
    return res.status_code == 200


# --- documents + ingestion preflight -------------------------------------------

def upload_document(token: str, org_id: str, workspace_id: str, name: str,
                    media_type: str, content: bytes,
                    document_id: str | None = None) -> tuple[str, str]:
    """Register + upload one file. Returns (document_id, version_id).
    document_id set → registers a NEW VERSION of that document."""
    scope = "workspace" if workspace_id else "global"
    payload: dict[str, Any] = {
        "scope": scope,
        "documentName": name,
        "mediaType": media_type,
        "fileSize": len(content),
    }
    if workspace_id:
        payload["workspaceId"] = workspace_id
    if document_id:
        payload["documentId"] = document_id
    res = _post("/document/register/init", token=token, json=payload)
    if res.status_code != 200:
        raise ApiError(res.status_code, f"register failed: {_detail(res)}")
    reg = res.json()
    upload_info = reg["upload"]
    upload_id, chunk_size = upload_info["uploadId"], upload_info["chunkSize"]

    # Upload each part via its presigned URL, mirroring frontend/lib/upload.ts.
    parts = []
    for part in upload_info["partUrls"]:
        start = (part["partNumber"] - 1) * chunk_size * 1024 * 1024
        end = min(part["partNumber"] * chunk_size * 1024 * 1024, len(content))
        with _api() as client:  # presigned URL may point at R2, not the API base
            res_part = client.put(part["url"], content=content[start:end])
        if res_part.status_code not in (200, 201):
            raise ApiError(res_part.status_code, f"part {part['partNumber']} upload failed")
        parts.append({"partNumber": part["partNumber"], "etag": res_part.headers.get("ETag", "")})

    import hashlib
    res_complete = _post(f"/document/register/{reg['versionId']}/complete", token=token, json={
        "uploadId": upload_id, "parts": parts,
        "hash": hashlib.sha256(content).hexdigest(),
    })
    if res_complete.status_code != 200:
        raise ApiError(res_complete.status_code, f"complete failed: {_detail(res_complete)}")
    return str(reg["documentId"]), str(reg["versionId"])


def wait_available(token: str, version_id: str, workspace_id: str | None = None,
                   timeout: float | None = None) -> str:
    """Poll until the version is available | processing_failed | security_failed.
    Returns the final status; raises on timeout. Polls /document/list when a
    workspace_id is given (there is no GET /document/{id}/versions route);
    otherwise falls back to a read-only DB status check."""
    deadline = time.monotonic() + (timeout or CONF.ingestion_wait_timeout)
    seen: str | None = None
    if workspace_id:
        url = f"/document/list?workspaceId={workspace_id}&pageSize=100"
        while time.monotonic() < deadline:
            res = _get(url, token=token)
            if res.status_code == 200:
                for d in res.json().get("documents", []):
                    for v in d.get("versions", []):
                        if v["versionId"] == version_id:
                            status = v["status"]
                            seen = status
                            if status == "available":
                                return "available"
                            if status in ("processing_failed", "security_failed", "quarantined"):
                                return status
            time.sleep(3)
        raise TimeoutError(f"version {version_id} did not reach a terminal state in {timeout or CONF.ingestion_wait_timeout}s")
    # No workspace context: read the status straight from the DB (read-only).
    from adapters import db_reader
    while time.monotonic() < deadline:
        rows = db_reader._read(
            "SELECT status FROM document_versions WHERE \"versionId\" = :v", {"v": version_id})
        if rows:
            status = rows[0]["status"]
            seen = status
            if status in ("available", "processing_failed", "security_failed", "quarantined"):
                return status
        time.sleep(3)
    raise TimeoutError(f"version {version_id} did not reach a terminal state in {timeout or CONF.ingestion_wait_timeout}s")


def _doc_id_for(version_id: str, token: str) -> str:
    res = _get("/document/global?page=1&pageSize=100", token=token)
    if res.status_code == 200:
        for d in res.json().get("documents", []):
            for v in d.get("versions", []):
                if v["versionId"] == version_id:
                    return d["documentId"]
    # Workspace-scoped docs aren't in /document/global — fall back to a DB
    # lookup (read-only, same boundary as the trace reader).
    from adapters import db_reader
    rows = db_reader._read(
        'SELECT "documentId"::text AS doc FROM document_versions WHERE "versionId" = :vid',
        {"vid": version_id},
    )
    if rows:
        return rows[0]["doc"]
    raise ApiError(404, f"no document found containing version {version_id}")


# --- conversations + SSE messages ------------------------------------------------

def create_conversation(token: str, workspace_id: str | None, title: str) -> str:
    res = _post("/chat/conversations", token=token,
                json={"workspaceId": workspace_id, "title": title})
    if res.status_code != 200:
        raise ApiError(res.status_code, f"conversation creation failed: {_detail(res)}")
    return str(res.json()["conversation"]["id"])


def send_message_stream(token: str, conversation_id: str, query: str,
                        document_ids: list[str] | None = None,
                        on_step=None, timeout: float | None = None) -> dict:
    """SSE-aware send: returns the final payload (same shape as the REST
    response) and collects step events. Parity-checkable against the
    persisted answer row."""
    events: list[dict] = []
    final: dict | None = None
    error: str | None = None
    with _api() as client:
        with client.stream(
            "POST",
            f"/chat/conversations/{conversation_id}/messages/stream",
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            json={"query": query, "documentIds": document_ids},
            timeout=timeout or CONF.timeout,
        ) as res:
            if res.status_code != 200:
                body = res.read().decode()
                raise ApiError(res.status_code, f"stream failed: {body[:200]}")
            buffer = ""
            for chunk in res.iter_text():
                buffer += chunk
                while "\n\n" in buffer:
                    frame, buffer = buffer.split("\n\n", 1)
                    etype, data = "", ""
                    for line in frame.split("\n"):
                        if line.startswith("event:"):
                            etype = line[6:].strip()
                        elif line.startswith("data:"):
                            data += line[5:].strip()
                    if not etype:
                        continue
                    try:
                        parsed = json.loads(data)
                    except Exception:
                        continue
                    if etype == "step":
                        events.append({"label": parsed.get("label"), "detail": parsed.get("detail")})
                        if on_step:
                            on_step(parsed)
                    elif etype == "done":
                        final = parsed["payload"]
                    elif etype == "error":
                        error = str(parsed.get("detail", "stream error"))
    if error:
        raise ApiError(500, error)
    if final is None:
        raise ApiError(500, "stream ended without a done event")
    return {"payload": final, "steps": events}


def get_messages(token: str, conversation_id: str) -> list[dict]:
    res = _get(f"/chat/conversations/{conversation_id}/messages", token=token)
    if res.status_code != 200:
        raise ApiError(res.status_code, f"get_messages failed: {_detail(res)}")
    return res.json()["messages"]


def delete_conversation(token: str, conversation_id: str) -> bool:
    res = _delete(f"/chat/conversations/{conversation_id}", token)
    return res.status_code == 200
