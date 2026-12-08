"""Configuration for Document Service."""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache

# Get the directory where this config.py file is located
CONFIG_DIR = Path(__file__).parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Database
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://postgres@localhost:5433/docusama"
    )

    # Database pool settings
    db_pool_size: int = int(os.getenv("DB_POOL_SIZE", "5"))
    db_max_overflow: int = int(os.getenv("DB_MAX_OVERFLOW", "10"))
    db_pool_timeout: int = int(os.getenv("DB_POOL_TIMEOUT", "30"))

    # Worker settings
    worker_poll_interval: int = int(os.getenv("WORKER_POLL_INTERVAL", "30"))  # seconds
    worker_batch_size: int = int(os.getenv("WORKER_BATCH_SIZE", "10"))

    # Security settings
    max_file_size: int = int(os.getenv("MAX_FILE_SIZE", str(50 * 1024 * 1024)))  # 50MB
    max_processing_size: int = int(os.getenv("MAX_PROCESSING_SIZE", str(50 * 1024 * 1024)))

    # Chunking guardrails: chunks shorter than this are never embedded or
    # indexed. Ultra-short chunks (figure placeholder captions like
    # "Figure: X reference asset.", table-header fragments, page refs) embed
    # near-identically to each other and cluster at ~0.49 cosine distance to
    # EVERY query — they otherwise crowd real content out of the backend's
    # top-k. Keep this value in sync with the backend's RAG_MIN_CHUNK_CHARS.
    min_chunk_chars: int = int(os.getenv("MIN_CHUNK_CHARS", "80"))

    # Tiered OCR: a real local OCR engine (tesseract — free, milliseconds per
    # page) absorbs scanned pages first; the VLM escalates only when OCR
    # output looks poor (handwriting, stamps, complex layouts). This replaces
    # the previous VLM-as-OCR behavior, which billed every scanned page at
    # full VLM rates (uncapped per document).
    ocr_provider: str = os.getenv("OCR_PROVIDER", "tesseract")  # tesseract|none
    tesseract_cmd: str = os.getenv("TESSERACT_CMD", "")  # Windows: C:\Program Files\Tesseract-OCR\tesseract.exe
    ocr_escalate_to_vlm: bool = os.getenv("OCR_ESCALATE_TO_VLM", "true").strip().lower() in ("1", "true", "yes", "on")
    # Escalation thresholds: fewer than min_chars, or less than min_alpha_ratio
    # alphanumeric content, is judged "poor" and escalates to the VLM.
    ocr_min_chars: int = int(os.getenv("OCR_MIN_CHARS", "40"))
    ocr_min_alpha_ratio: float = float(os.getenv("OCR_MIN_ALPHA_RATIO", "0.55"))

    # ClamAV
    clamav_host: str = os.getenv("CLAMAV_HOST", "127.0.0.1")
    clamav_port: int = int(os.getenv("CLAMAV_PORT", "3310"))
    clamav_timeout: int = int(os.getenv("CLAMAV_TIMEOUT", "120"))
    # Directory where scanned files are staged. MUST be the host path of the
    # Docker volume also mounted into the ClamAV container (/shared), because
    # ClamAV's SCAN command operates on paths visible to the daemon.
    # If ClamAV runs natively (not in Docker), set this equal to the system
    # temp dir and CLAMAV_SHARED_MOUNT_CONTAINER to "" (no translation).
    security_scan_dir: str = os.getenv("SECURITY_SCAN_DIR", r"D:\Projects\DocuSama\clamav")
    # Path of that same volume inside the container ("" disables translation).
    clamav_shared_mount_container: str = os.getenv("CLAMAV_SHARED_MOUNT_CONTAINER", "/shared")

    # Embedding provider for ingestion indexing. Empty/"none"/"local" uses the
    # local SentenceTransformer (INGESTION_EMBEDDING_MODEL). Remote providers
    # read their credentials from the matching provider's section below.
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-8B")
    embedding_timeout: float = float(os.getenv("EMBEDDING_TIMEOUT", "120"))
    # Optional truncation request; the API may ignore it (see remote_providers).
    # 0 = the model's native dimension.
    embedding_dimensions: int = int(os.getenv("EMBEDDING_DIMENSIONS", "0"))
    # pgvector column size - must match the embedding output dimension above
    # and the document_chunks table DDL.
    vector_dimension: int = int(os.getenv("VECTOR_DIMENSION", "4096"))

    # Fallback OCR/Vision provider (VLM). Empty or "none" disables VLM
    # fallbacks; flagged pages are queued as manual-review pending actions.
    fallback_provider: str = os.getenv("FALLBACK_PROVIDER", "")
    fallback_timeout: float = float(os.getenv("FALLBACK_TIMEOUT", "120"))
    fallback_max_tokens: int = int(os.getenv("FALLBACK_MAX_TOKENS", "2048"))

    # Nebius Token Factory (OpenAI-compatible vision API)
    nebius_api_key: str = os.getenv("NEBIUS_API_KEY", "")
    nebius_base_url: str = os.getenv(
        "NEBIUS_BASE_URL", "https://api.studio.nebius.ai/v1"
    )
    nebius_vision_model: str = os.getenv(
        "NEBIUS_VISION_MODEL", "google/gemma-3-27b-it"
    )

    # R2/Object Storage
    r2_account_id: str = os.getenv("R2_ACCOUNT_ID", "")
    r2_access_key_id: str = os.getenv("R2_ACCESS_KEY_ID", "")
    r2_secret_access_key: str = os.getenv("R2_SECRET_ACCESS_KEY", "")
    r2_bucket_name: str = os.getenv("R2_BUCKET_NAME", "")
    r2_endpoint: str = os.getenv("R2_ENDPOINT", "")

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    class Config:
        env_file = CONFIG_DIR / ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()