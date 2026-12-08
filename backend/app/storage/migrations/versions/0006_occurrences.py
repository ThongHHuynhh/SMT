"""Action occurrences with correction revisions, and raw-prompt answers.

New tables only; events, alerts and the 0005 tables are unchanged. An older release does
not start on a database at this revision: run ``vi db-downgrade 0005 --yes`` first (drops
the three tables and their rows).

Revision ID: 0006
Revises: 0005
"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "occurrences",
        sa.Column("occurrence_id", sa.String(64), primary_key=True),
        sa.Column("station_id", sa.String(64), nullable=False),
        sa.Column("deployment_revision", sa.Integer()),
        sa.Column("monitor_id", sa.String(64), nullable=False),
        sa.Column("entity_id", sa.String(128), nullable=False),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("camera_id", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("machine_status", sa.String(16), nullable=False),
        sa.Column("first_ts", sa.Float(), nullable=False),
        sa.Column("last_ts", sa.Float(), nullable=False),
        sa.Column("completed_ts", sa.Float()),
        sa.Column("reason", sa.String(512), nullable=False),
        sa.Column("record", sa.JSON(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("synthetic", sa.Boolean(), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_occurrences_station_status", "occurrences", ["station_id", "status"])
    op.create_index("ix_occurrences_recorded_at", "occurrences", ["recorded_at"])
    op.create_table(
        "occurrence_revisions",
        sa.Column("occurrence_id", sa.String(64), primary_key=True),
        sa.Column("revision", sa.Integer(), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("previous_status", sa.String(16), nullable=False),
        sa.Column("reason", sa.String(512), nullable=False),
        sa.Column("reviewer", sa.String(128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "raw_results",
        sa.Column("request_id", sa.String(64), primary_key=True),
        sa.Column("station_id", sa.String(64), nullable=False),
        sa.Column("monitor_id", sa.String(64), nullable=False),
        sa.Column("camera_id", sa.String(64), nullable=False),
        sa.Column("mode", sa.String(8), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("validity", sa.String(16), nullable=False),
        sa.Column("t_start", sa.Float(), nullable=False),
        sa.Column("t_end", sa.Float(), nullable=False),
        sa.Column("record", sa.JSON(), nullable=False),
        sa.Column("synthetic", sa.Boolean(), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_raw_results_recorded_at", "raw_results", ["recorded_at"])


def downgrade() -> None:
    op.drop_index("ix_raw_results_recorded_at", table_name="raw_results")
    op.drop_table("raw_results")
    op.drop_table("occurrence_revisions")
    op.drop_index("ix_occurrences_recorded_at", table_name="occurrences")
    op.drop_index("ix_occurrences_station_status", table_name="occurrences")
    op.drop_table("occurrences")
