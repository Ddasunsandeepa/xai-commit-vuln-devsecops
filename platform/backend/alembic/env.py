import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parents[1] / ".env")
from alembic import context
from sqlalchemy import create_engine
from app.models.domain import Base
url = os.environ.get("VULNINTEL_MIGRATION_DATABASE_URL")
if not url:
    raise RuntimeError("Set the separate migration database URL")
engine = create_engine(url, hide_parameters=True)
with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
    with context.begin_transaction():
        context.run_migrations()
