"""Celery application configuration for Kivi ingestion pipeline."""
from celery import Celery
from config import settings

celery_app = Celery(
    "kivi",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["tasks"]
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
)