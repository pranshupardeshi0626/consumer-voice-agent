"""SQLAlchemy 2.0 database engine and session factory (used by FastAPI backend)."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from cva.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for SQLAlchemy ORM models."""


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    settings = get_settings().as_role("api")
    return create_engine(
        settings.sqlalchemy_url, pool_pre_ping=True, pool_size=10, max_overflow=5, pool_timeout=10
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), autoflush=False, autocommit=False, expire_on_commit=False)


def get_db_session() -> Iterator[Session]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    session_factory = get_session_factory()
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
