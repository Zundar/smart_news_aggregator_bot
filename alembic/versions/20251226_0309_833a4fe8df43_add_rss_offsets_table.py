"""add rss_offsets table

Revision ID: 833a4fe8df43
Revises: 52acab6f23e1
Create Date: 2025-12-26 03:09:52.838124

"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "833a4fe8df43"
down_revision: str | None = "52acab6f23e1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade database schema."""
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    tables = inspector.get_table_names()

    # Create rss_offsets only if not exists
    if "rss_offsets" not in tables:
        op.create_table(
            "rss_offsets",
            sa.Column("channel_username", sa.String(length=255), nullable=False),
            sa.Column("last_post_id", sa.BigInteger(), nullable=False),
            sa.Column(
                "updated_at",
                sa.DateTime(timezone=True),
                server_default=sa.text("(CURRENT_TIMESTAMP)"),
                nullable=False,
            ),
            sa.PrimaryKeyConstraint("channel_username"),
        )

    # Update existing NULL values to 0 before setting NOT NULL
    op.execute("UPDATE users SET likes_count = 0 WHERE likes_count IS NULL")

    # Use batch_alter_table for SQLite compatibility
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.alter_column(
            "likes_count", existing_type=sa.BIGINT(), nullable=False, server_default="0"
        )


def downgrade() -> None:
    """Downgrade database schema."""
    with op.batch_alter_table("users", schema=None) as batch_op:
        batch_op.alter_column("likes_count", existing_type=sa.BIGINT(), nullable=True)

    op.drop_table("rss_offsets")
