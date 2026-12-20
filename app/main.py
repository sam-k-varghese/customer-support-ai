
import logging

from fastapi import FastAPI

from app.core.config import settings
from app.api.routes.tickets import router as tickets_router

# Import models so SQLAlchemy knows about them
from app.db.models import Ticket
from app.db.base import Base
from app.db.session import engine, ensure_database_exists


logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="AI-powered customer support ticket intelligence platform",
)


@app.on_event("startup")
def initialize_database():
    logger.info("Initializing database")
    ensure_database_exists()
    Base.metadata.create_all(bind=engine)
    logger.info("Database initialization complete")


app.include_router(tickets_router)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": settings.app_name,
        "environment": settings.app_env,
    }
