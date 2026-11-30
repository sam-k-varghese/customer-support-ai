
import logging
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.core.config import settings

logger = logging.getLogger(__name__)


def ensure_database_exists():
    """
    Connects to the default PostgreSQL administrative database ('postgres')
    and creates the target database if it doesn't already exist.
    """
    url = make_url(settings.database_url)
    db_name = url.database
    if not db_name:
        return

    admin_url = url.set(database="postgres")
    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")

    try:
        with admin_engine.connect() as conn:
            query = text("SELECT 1 FROM pg_database WHERE datname = :db_name")
            exists = conn.execute(query, {"db_name": db_name}).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{db_name}"'))
                logger.info(f"Database '{db_name}' created successfully.")
    except Exception as exc:
        logger.warning(f"Could not verify/create database '{db_name}': {exc}")
    finally:
        admin_engine.dispose()


engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
