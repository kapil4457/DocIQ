"""Evaluation service configuration — env-driven, mirrors backend/document_service patterns."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(Path(__file__).resolve().parent / ".env.local", override=True)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


class EvalConfig:
    api_base: str = os.getenv("EVAL_API_BASE", "http://localhost:8000")
    api_token: str | None = os.getenv("EVAL_API_TOKEN") or None
    super_admin_email: str = os.getenv("EVAL_SUPER_ADMIN_EMAIL", "")
    super_admin_password: str = os.getenv("EVAL_SUPER_ADMIN_PASSWORD", "")
    state_file: str = os.getenv("EVAL_STATE_FILE", str(Path(__file__).resolve().parent / ".eval_state.json"))

    db_host: str = os.getenv("EVAL_DB_HOST", "localhost")
    db_port: int = _env_int("EVAL_DB_PORT", 5433)
    db_name: str = os.getenv("EVAL_DB_NAME", "docusama")
    db_user: str = os.getenv("EVAL_DB_USER", "postgres")
    db_password: str = os.getenv("EVAL_DB_PASSWORD", "password")

    judge_model: str = os.getenv("EVAL_JUDGE_MODEL", "zai-org/GLM-5.3-Flash")
    judge_base_url: str = os.getenv("EVAL_JUDGE_BASE_URL", "https://api.studio.nebius.ai/v1")
    judge_api_key: str = os.getenv("EVAL_JUDGE_API_KEY", "")
    judge_embedding_model: str = os.getenv("EVAL_JUDGE_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-8B")

    concurrency: int = _env_int("EVAL_CONCURRENCY", 3)
    timeout: float = _env_float("EVAL_TIMEOUT", 180.0)
    max_cost_usd: float = _env_float("EVAL_MAX_COST_USD", 30.0)
    seed: int = _env_int("EVAL_SEED", 42)
    ingestion_wait_timeout: float = _env_float("EVAL_INGESTION_WAIT_TIMEOUT", 600.0)

    langsmith_enabled: bool = _env_bool("EVAL_LANGSMITH_ENABLED", False)

    # Price per 1M tokens for the run's RESPONSE model (defaults match the
    # confirmed Nebius pricing for the cheap-tier primary Qwen3-30B-A3B).
    price_per_m_input: float = _env_float("EVAL_PRICE_PER_M_INPUT", 0.10)
    price_per_m_output: float = _env_float("EVAL_PRICE_PER_M_OUTPUT", 0.30)

    root: Path = Path(__file__).resolve().parent
    datasets_dir: Path = root / "datasets"
    goldens_dir: Path = root / "goldens"
    reports_dir: Path = root / "reports"


def get_eval_config() -> EvalConfig:
    return EvalConfig()
