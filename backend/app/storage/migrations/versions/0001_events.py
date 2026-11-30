"""Events table.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "events",
        sa.Column("event_id", sa.String(64), primary_key=True),
        sa.Column("category", sa.String(64), nullable=False),
        sa.Column("ts", sa.Float, nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("station_id", sa.String(64), nullable=False),
        sa.Column("camera_id", sa.String(64), nullable=False),
        sa.Column("deployment_revision", sa.Integer),
        sa.Column("verification", sa.String(32), nullable=False),
        sa.Column("review_status", sa.String(32), nullable=False),
        sa.Column("score", sa.Float),
        sa.Column("recipe_id", sa.String(128)),
        sa.Column("recipe_version", sa.Integer),
        sa.Column("cycle_id", sa.String(64)),
        sa.Column("product_id", sa.String(64)),
        sa.Column("observed_action", sa.String(256)),
        sa.Column("expected_action", sa.String(256)),
        sa.Column("model_version", sa.String(128)),
        sa.Column("clip_path", sa.String(512)),
        sa.Column("evidence", sa.JSON, nullable=False),
    )
    op.create_index("ix_events_recorded_at", "events", ["recorded_at"])
    op.create_index("ix_events_station_category", "events", ["station_id", "category"])


def downgrade() -> None:
    op.drop_index("ix_events_station_category", table_name="events")
    op.drop_index("ix_events_recorded_at", table_name="events")
    op.drop_table("events")
