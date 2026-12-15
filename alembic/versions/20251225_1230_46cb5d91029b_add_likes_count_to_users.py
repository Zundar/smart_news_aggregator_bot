"""add_likes_count_to_users

Revision ID: 46cb5d91029b
Revises: a2e7008e10e5
Create Date: 2025-12-25 12:30:24.912603

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "46cb5d91029b"
down_revision: str | None = "facf9abcfe40"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade database schema."""
    # Add likes_count column to users table
    op.add_column("users", sa.Column("likes_count", sa.BigInteger(), nullable=True, default=0))


def downgrade() -> None:
    """Downgrade database schema."""
    pass
