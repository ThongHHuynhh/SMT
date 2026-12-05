"""Devices (cloud: enrolled edge PCs and their tokens) and the event outbox (edge: events
still to push to the cloud).

New tables only; the events table is unchanged. An older release does not start on a
database at this revision: run ``vi db-downgrade 0002`` first (drops both tables).

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "devices",
        sa.Column("device_id", sa.String(32), primary_key=True),
        sa.Column("station_id", sa.String(64), nullable=False),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("code_hash", sa.String(64), unique=True),
        sa.Column("code_expires_at", sa.DateTime(timezone=True)),
        sa.Column("token_hash", sa.String(64), unique=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("enrolled_at", sa.DateTime(timezone=True)),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("last_seen_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_devices_station", "devices", ["station_id"])
    op.create_table(
        "event_outbox",
        sa.Column("event_id", sa.String(64), primary_key=True),
        sa.Column("queued_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_event_outbox_queued_at", "event_outbox", ["queued_at"])


def downgrade() -> None:
    op.drop_index("ix_event_outbox_queued_at", table_name="event_outbox")
    op.drop_table("event_outbox")
    op.drop_index("ix_devices_station", table_name="devices")
    op.drop_table("devices")
