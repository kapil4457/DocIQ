import os
from sqlalchemy.engine import URL
from dotenv import load_dotenv

load_dotenv()


def get_database_url() -> URL:
    # POSTGRES_SSLMODE: set to "require" for managed hosts (Supabase, RDS,
    # Neon) that refuse plaintext connections. Empty/unset = local default.
    sslmode = os.getenv("POSTGRES_SSLMODE", "").strip()
    return URL.create(
        drivername="postgresql+psycopg",
        username=os.getenv("POSTGRES_USERNAME", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", "password"),
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "postgres"),
        query={"sslmode": sslmode} if sslmode else {},
    )
