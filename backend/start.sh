#!/bin/sh
set -e

# 1. Start local Redis inside the container
redis-server --daemonize yes --bind 127.0.0.1 --port 6379

# 2. Apply database migrations
alembic upgrade head

# 3. Start Celery worker in background (concurrency=1 keeps RAM under 4 GiB)
celery -A celery_app worker --loglevel=info --concurrency=1 &

# 4. Start FastAPI behind Azure Container Apps HTTPS reverse proxy
exec uvicorn main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips="*"
