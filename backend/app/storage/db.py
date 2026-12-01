"""Database engine and schema migrations.

SQLite on the edge, PostgreSQL in the cloud; both through SQLAlchemy. The
schema is owned by Alembic migrations in ``storage/migrations``, applied with
``upgrade_database``. Never call ``create_all``: every schema change is a
migration so old databases upgrade in place.
"""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import StaticPool

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_MIGRATION_LOCK_ID = 726_100_001  # Postgres advisory lock key for schema upgrades


def make_engine(url: str) -> Engine:
    parsed = make_url(url)
    backend = parsed.get_backend_name()
    if backend == "postgresql":
        if parsed.drivername == "postgresql":
            parsed = parsed.set(drivername="postgresql+psycopg")
        return create_engine(parsed, pool_pre_ping=True)
    if backend != "sqlite":
        raise ValueError(f"unsupported database {backend!r}; use sqlite or postgresql")

    in_memory = parsed.database in (None, "", ":memory:")
    if in_memory:
        # One shared connection, or every thread would get its own empty database.
        engine = create_engine(parsed, connect_args={"check_same_thread": False},
                               poolclass=StaticPool)
    else:
        assert parsed.database is not None
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(parsed, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _sqlite_pragmas(dbapi_connection, _record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        if not in_memory:
            cursor.execute("PRAGMA journal_mode=WAL")  # readers do not block the writer
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return engine


def upgrade_database(engine: Engine, revision: str = "head") -> None:
    """Apply migrations. Safe to call from several processes at once."""
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    with engine.begin() as connection:
        if connection.dialect.name == "postgresql":
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"),
                               {"key": _MIGRATION_LOCK_ID})
        config.attributes["connection"] = connection
        command.upgrade(config, revision)


def downgrade_database(engine: Engine, revision: str) -> None:
    """Undo migrations down to ``revision`` (e.g. "0001"), to go back to an older release.

    The current release upgrades again on its next start, so run the older release
    afterwards. Columns removed by a downgrade lose their data.
    """
    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    with engine.begin() as connection:
        if connection.dialect.name == "postgresql":
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"),
                               {"key": _MIGRATION_LOCK_ID})
        config.attributes["connection"] = connection
        command.downgrade(config, revision)
