"""Alembic environment. The caller passes an open connection in ``config.attributes``."""

from alembic import context

from app.storage.events import Base

connection = context.config.attributes.get("connection")
if connection is None:
    raise RuntimeError("run migrations through app.storage.db.upgrade_database")

context.configure(connection=connection, target_metadata=Base.metadata,
                  render_as_batch=connection.dialect.name == "sqlite")
with context.begin_transaction():
    context.run_migrations()
