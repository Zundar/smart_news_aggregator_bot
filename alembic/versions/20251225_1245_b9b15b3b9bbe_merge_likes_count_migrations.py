"""merge_likes_count_migrations

Revision ID: b9b15b3b9bbe
Revises: a2e7008e10e5, 46cb5d91029b
Create Date: 2025-12-25 12:45:16.937027

"""

from collections.abc import Sequence

# revision identifiers, used by Alembic.
revision: str = "b9b15b3b9bbe"
down_revision: str | tuple[str, str] | None = ("a2e7008e10e5", "46cb5d91029b")
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade database schema."""
    pass


def downgrade() -> None:
    """Downgrade database schema."""
    pass
