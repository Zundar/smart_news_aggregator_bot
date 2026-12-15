"""add_cached_avoidances_to_users

Revision ID: a9f7d1c42e11
Revises: be99ceb32b3b
Create Date: 2026-02-17 17:30:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a9f7d1c42e11"
down_revision: str | None = "be99ceb32b3b"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade database schema."""
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.add_column(sa.Column("cached_avoidances", sa.JSON(), nullable=True))


def downgrade() -> None:
    """Downgrade database schema."""
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.drop_column("cached_avoidances")
