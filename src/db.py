from __future__ import annotations

import os
import psycopg
from pgvector.psycopg import register_vector

DEFAULT_DATABASE_URL = "postgresql://photos:photos@localhost:5432/photos"


def get_connection() -> psycopg.Connection:
    dsn = os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    conn = psycopg.connect(dsn)
    register_vector(conn)
    return conn
