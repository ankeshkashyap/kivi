"""Database engine, session factory, declarative base, and FastAPI dependency."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config import settings


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for all Kivi models."""

    pass


# Use psycopg2 driver explicitly for PostgreSQL URLs that omit the +psycopg2 suffix.
database_url = settings.database_url
if database_url.startswith("postgresql://") and "+" not in database_url:
    database_url = database_url.replace("postgresql://", "postgresql+psycopg2://")

engine = create_engine(database_url)
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


def get_db() -> Session:
    """FastAPI dependency that yields a database session per request.

    The session is always closed after the request, even on error.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()