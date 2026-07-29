"""
SQLAlchemy models and database initialisation (SQLite for local dev).
Set DATABASE_URL in .env for PostgreSQL in production.
"""
import os
from contextlib import contextmanager

from sqlalchemy import Boolean, Column, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./storage/pool_safety.db",
)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},  # needed for SQLite
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class AlertModel(Base):
    __tablename__ = "alerts"

    id            = Column(Integer, primary_key=True, index=True, autoincrement=True)
    timestamp     = Column(String,  nullable=False)
    camera_id     = Column(String,  nullable=False, index=True)
    event_type    = Column(String,  nullable=False)
    snapshot_path = Column(String,  nullable=True)
    details       = Column(Text,    nullable=True)
    acknowledged  = Column(Boolean, default=False)


def init_db() -> None:
    """Create all tables if they don't exist."""
    import pathlib
    pathlib.Path("storage").mkdir(exist_ok=True)
    Base.metadata.create_all(bind=engine)


@contextmanager
def get_session() -> Session:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
