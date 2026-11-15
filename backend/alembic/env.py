import os
from logging.config import fileConfig
from sqlalchemy import engine_from_config
from sqlalchemy import pool
from alembic import context
from dotenv import load_dotenv

# 1. Load the .env file explicitly
load_dotenv()

# 2. Import your Base from database.py
from database import Base

# this is the Alembic Config object
config = context.config

# 3. Override the sqlalchemy.url with your actual DATABASE_URL from .env
db_url = os.getenv("DATABASE_URL")
if not db_url:
    raise ValueError("DATABASE_URL is not set in the .env file")
config.set_main_option("sqlalchemy.url", db_url)

# Interpret the config file for Python logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# 4. Link the metadata for autogenerate support
target_metadata = Base.metadata