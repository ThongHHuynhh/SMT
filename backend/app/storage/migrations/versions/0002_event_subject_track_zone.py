"""Events: subject, track_id and zone_id (who/what, which one, where).

All nullable: rows written before this migration read as null, and code from
before it keeps working on the upgraded table (it never names these columns).

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("events") as batch:
        batch.add_column(sa.Column("subject", sa.String(128)))
        batch.add_column(sa.Column("track_id", sa.String(64)))
        batch.add_column(sa.Column("zone_id", sa.String(64)))
    op.create_index("ix_events_station_zone", "events", ["station_id", "zone_id"])


def downgrade() -> None:
    op.drop_index("ix_events_station_zone", table_name="events")
    with op.batch_alter_table("events") as batch:
        batch.drop_column("zone_id")
        batch.drop_column("track_id")
        batch.drop_column("subject")
