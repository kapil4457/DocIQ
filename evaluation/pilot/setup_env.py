"""One-time pilot bootstrap: mint a super-admin access token directly from
backend/.env (JWT secret + user id via SQL) and write evaluation/.env.
Run with the EVALUATION venv:  .venv/Scripts/python.exe pilot/setup_env.py

No backend-module imports — avoids the config name collision."""

import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[1]
BACKEND = EVAL_ROOT.parent / "backend"
sys.path.insert(0, str(EVAL_ROOT))

# parse backend/.env manually (avoid importing backend config)
env = {}
for line in (BACKEND / ".env").read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        key, _, value = line.partition("=")
        env[key.strip()] = value.strip()

import jwt  # noqa: E402
import psycopg  # noqa: E402

now = datetime.now(timezone.utc)
payload = {
    "sub": None,  # filled below
    "role": "super_admin",
    "type": "access",
    "iat": now,
    "exp": now + timedelta(minutes=60),
    "jti": uuid.uuid4().hex,
}
conn = psycopg.connect(
    host=env.get("POSTGRES_HOST", "localhost"), port=int(env.get("POSTGRES_PORT", "5432")),
    dbname=env.get("POSTGRES_DB", "docusama"), user=env.get("POSTGRES_USERNAME", "postgres"),
    password=env.get("POSTGRES_PASSWORD", "password"),
)
row = conn.execute("SELECT id FROM users WHERE role = 'super_admin' LIMIT 1").fetchone()
conn.close()
if not row:
    raise SystemExit("no super admin user found")
payload["sub"] = str(row[0])

token = jwt.encode(payload, env["JWT_SECRET_KEY"], algorithm="HS256")

env_path = EVAL_ROOT / ".env"
if env_path.exists():
    print(f"{env_path} already exists — not overwritten (delete it to re-mint)")
else:
    env_path.write_text(
        f"EVAL_API_TOKEN={token}\n"
        f"EVAL_JUDGE_API_KEY={env.get('NEBIUS_API_KEY', '')}\n"
        "EVAL_JUDGE_MODEL=zai-org/GLM-5.3-Flash\n"
        "EVAL_DB_HOST=localhost\nEVAL_DB_PORT=5433\nEVAL_DB_NAME=docusama\n"
        "EVAL_DB_USER=postgres\nEVAL_DB_PASSWORD=password\n"
    )
    print(f"wrote {env_path} (super-admin token minted, 60-min expiry)")
