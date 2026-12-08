"""The node behind each event, and how each node behaved per minute (dashboard).

Adds ``events.node_id`` (nullable: older events have none) with an index, and the
``node_stats`` table. An older release does not start on a database at this revision: run
``vi db-downgrade 0006 --yes`` first (drops the column, its index and the table with its rows).

Revision ID: 0007
Revises: 0006
"""

import sqlalchemy as sa
from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("events") as batch:
        batch.add_column(sa.Column("node_id", sa.String(64)))
    op.create_index("ix_events_node", "events", ["deployment_revision", "node_id"])
    op.create_table(
        "node_stats",
        sa.Column("station_id", sa.String(64), primary_key=True),
        sa.Column("deployment_revision", sa.Integer(), primary_key=True),
        sa.Column("node_id", sa.String(64), primary_key=True),
        sa.Column("minute", sa.DateTime(timezone=True), primary_key=True),
        sa.Column("runs", sa.Integer(), nullable=False),
        sa.Column("ok", sa.Integer(), nullable=False),
        sa.Column("failed", sa.Integer(), nullable=False),
        sa.Column("skipped", sa.Integer(), nullable=False),
        sa.Column("ms_sum", sa.Float(), nullable=False),
        sa.Column("ms_p95", sa.Float(), nullable=False),
        sa.Column("ms_max", sa.Float(), nullable=False),
        sa.Column("events", sa.Integer(), nullable=False),
        sa.Column("last_error", sa.String(512)),
    )


def downgrade() -> None:
    op.drop_table("node_stats")
    op.drop_index("ix_events_node", table_name="events")
    with op.batch_alter_table("events") as batch:
        batch.drop_column("node_id")
