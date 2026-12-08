"""Observations, state transitions, inspections and their correction revisions.

New tables only; events and alerts are unchanged. An older release does not start on a
database at this revision: run ``vi db-downgrade 0004 --yes`` first (drops the four tables
and their rows).

Revision ID: 0005
Revises: 0004
"""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "observations",
        sa.Column("observation_id", sa.String(64), primary_key=True),
        sa.Column("station_id", sa.String(64), nullable=False),
        sa.Column("deployment_revision", sa.Integer()),
        sa.Column("monitor_id", sa.String(64), nullable=False),
        sa.Column("entity_id", sa.String(128), nullable=False),
        sa.Column("camera_id", sa.String(64), nullable=False),
        sa.Column("source_session", sa.String(128), nullable=False),
        sa.Column("predicate", sa.String(64), nullable=False),
        sa.Column("value", sa.JSON()),
        sa.Column("value_type", sa.String(16), nullable=False),
        sa.Column("validity", sa.String(16), nullable=False),
        sa.Column("reason", sa.String(512), nullable=False),
        sa.Column("t_start", sa.Float(), nullable=False),
        sa.Column("t_end", sa.Float(), nullable=False),
        sa.Column("completed_ts", sa.Float(), nullable=False),
        sa.Column("clock", sa.String(16), nullable=False),
        sa.Column("uncertainty_s", sa.Float(), nullable=False),
        sa.Column("cycle_id", sa.String(64)),
        sa.Column("inspection_id", sa.String(64)),
        sa.Column("trigger_event_id", sa.String(64)),
        sa.Column("outcome", sa.String(16)),
        sa.Column("record", sa.JSON(), nullable=False),
        sa.Column("synthetic", sa.Boolean(), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_observations_recorded_at", "observations", ["recorded_at"])
    op.create_index("ix_observations_station_monitor", "observations",
                    ["station_id", "monitor_id", "entity_id"])
    op.create_table(
        "state_transitions",
        sa.Column("transition_id", sa.String(64), primary_key=True),
        sa.Column("station_id", sa.String(64), nullable=False),
        sa.Column("deployment_revision", sa.Integer()),
        sa.Column("monitor_id", sa.String(64), nullable=False),
        sa.Column("entity_id", sa.String(128), nullable=False),
        sa.Column("predicate", sa.String(64), nullable=False),
        sa.Column("transition", sa.String(16), nullable=False),
        sa.Column("from_value", sa.JSON()),
        sa.Column("to_value", sa.JSON()),
        sa.Column("ts", sa.Float(), nullable=False),
        sa.Column("effective_ts", sa.Float()),
        sa.Column("confirmed_ts", sa.Float()),
        sa.Column("record", sa.JSON(), nullable=False),
        sa.Column("synthetic", sa.Boolean(), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_state_transitions_recorded_at", "state_transitions", ["recorded_at"])
    op.create_index("ix_state_transitions_key", "state_transitions",
                    ["station_id", "monitor_id", "entity_id"])
    op.create_table(
        "inspections",
        sa.Column("inspection_id", sa.String(64), primary_key=True),
        sa.Column("station_id", sa.String(64), nullable=False),
        sa.Column("deployment_revision", sa.Integer()),
        sa.Column("monitor_id", sa.String(64), nullable=False),
        sa.Column("entity_id", sa.String(128), nullable=False),
        sa.Column("predicate", sa.String(64), nullable=False),
        sa.Column("action", sa.String(256)),
        sa.Column("camera_id", sa.String(64), nullable=False),
        sa.Column("trigger_event_id", sa.String(64), nullable=False),
        sa.Column("cycle_id", sa.String(64)),
        sa.Column("trigger_ts", sa.Float(), nullable=False),
        sa.Column("deadline_ts", sa.Float()),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("machine_status", sa.String(16), nullable=False),
        sa.Column("expected", sa.JSON()),
        sa.Column("observed", sa.JSON()),
        sa.Column("reason", sa.String(512), nullable=False),
        sa.Column("evidence", sa.JSON(), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column("synthetic", sa.Boolean(), nullable=False),
        sa.Column("opened_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True)),
    )
    op.create_index("ix_inspections_station_status", "inspections", ["station_id", "status"])
    op.create_index("ix_inspections_opened_at", "inspections", ["opened_at"])
    op.create_table(
        "inspection_revisions",
        sa.Column("inspection_id", sa.String(64), primary_key=True),
        sa.Column("revision", sa.Integer(), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("previous_status", sa.String(16), nullable=False),
        sa.Column("reason", sa.String(512), nullable=False),
        sa.Column("reviewer", sa.String(128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("inspection_revisions")
    op.drop_index("ix_inspections_opened_at", table_name="inspections")
    op.drop_index("ix_inspections_station_status", table_name="inspections")
    op.drop_table("inspections")
    op.drop_index("ix_state_transitions_key", table_name="state_transitions")
    op.drop_index("ix_state_transitions_recorded_at", table_name="state_transitions")
    op.drop_table("state_transitions")
    op.drop_index("ix_observations_station_monitor", table_name="observations")
    op.drop_index("ix_observations_recorded_at", table_name="observations")
    op.drop_table("observations")
