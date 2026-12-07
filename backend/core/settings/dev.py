"""
Development settings for TurboLife AI backend.
Supports optional PostgreSQL via DATABASE_URL, falling back to SQLite for local dev.
"""

import os
import dj_database_url
from .base import *  # noqa: F401, F403

DEBUG = True

ALLOWED_HOSTS = [
    h.strip()
    for h in os.getenv("ALLOWED_HOSTS", "localhost,127.0.0.1,testserver,*").split(",")
    if h.strip()
]

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
if DATABASE_URL:
    DATABASES = {
        "default": dj_database_url.parse(
            DATABASE_URL,
            conn_max_age=60,
            ssl_require=False,
        )
    }
else:
    SQLITE_DB_NAME = os.getenv("SQLITE_DB_NAME", "db_turbolife.sqlite3")
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BASE_DIR / SQLITE_DB_NAME,  # noqa: F405
        }
    }

# Allow Browsable API in development alongside JSON renderer
REST_FRAMEWORK["DEFAULT_RENDERER_CLASSES"] = (  # noqa: F405
    "rest_framework.renderers.JSONRenderer",
    "rest_framework.renderers.BrowsableAPIRenderer",
)
