"""add_flood_control_until_to_users

Revision ID: 52acab6f23e1
Revises: b9b15b3b9bbe
Create Date: 2025-12-25 12:55:40.045786

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "52acab6f23e1"
down_revision: str | None = "b9b15b3b9bbe"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade database schema."""
    # Add flood_control_until column to users table
    op.add_column(
        "users", sa.Column("flood_control_until", sa.DateTime(timezone=True), nullable=True)
    )


def downgrade() -> None:
    """Downgrade database schema."""
    # Remove flood_control_until column from users table
    op.drop_column("users", "flood_control_until")
