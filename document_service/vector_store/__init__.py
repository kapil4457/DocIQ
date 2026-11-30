from .models import DocumentChunkRecord, VECTOR_DIMENSION

__all__ = ["VectorRepository", "DocumentChunkRecord", "VECTOR_DIMENSION"]


def __getattr__(name):
    # Imported lazily: repository.py depends on database.SessionLocal, which
    # would create a circular import if pulled in while database.py itself is
    # still initializing (database imports this package to register models).
    if name == "VectorRepository":
        from .repository import VectorRepository
        return VectorRepository
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
