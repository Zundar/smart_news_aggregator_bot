"""add_last_feed_requested_at_to_users

Revision ID: c1f5d24a7b3e
Revises: a9f7d1c42e11
Create Date: 2026-02-18 06:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c1f5d24a7b3e"
down_revision: str | None = "a9f7d1c42e11"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade database schema."""
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.add_column(sa.Column("last_feed_requested_at", sa.DateTime(timezone=True)))


def downgrade() -> None:
    """Downgrade database schema."""
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_column("last_feed_requested_at")
