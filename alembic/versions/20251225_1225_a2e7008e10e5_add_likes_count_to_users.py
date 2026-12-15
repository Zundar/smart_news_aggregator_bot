"""add_likes_count_to_users

Revision ID: a2e7008e10e5
Revises: facf9abcfe40
Create Date: 2025-12-25 12:25:18.997405

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a2e7008e10e5"
down_revision: str | None = "facf9abcfe40"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade database schema."""
    # Add likes_count column to users table
    # SQLite doesn't support ALTER COLUMN, so we'll rely on model defaults
    op.add_column("users", sa.Column("likes_count", sa.BigInteger(), nullable=True))

    # Set default value for existing rows
    op.execute("UPDATE users SET likes_count = 0 WHERE likes_count IS NULL")


def downgrade() -> None:
    """Downgrade database schema."""
    # Remove likes_count column from users table
    op.drop_column("users", "likes_count")
