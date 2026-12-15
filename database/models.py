"""
SQLAlchemy Async ORM Models.

Models:
    - User: Telegram user with cached preference vectors
    - Source: News source (channel/chat)
    - Message: Ingested message with content hash for deduplication

Note on vectors:
    User.cached_preferences stores NORMALIZED vectors (L2 norm = 1).
    User.cached_avoidances stores NORMALIZED negative vectors (L2 norm = 1).
    This allows cosine similarity to be computed via simple dot product.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    LargeBinary,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.sqlite import JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all models."""

    type_annotation_map = {
        dict[str, Any]: JSON,
        list[Any]: JSON,
    }


class User(Base):
    """
    Telegram user model.

    Attributes:
        user_id: Telegram user ID (BigInt for future-proofing)
        username: Telegram username (optional)
        is_active: Whether user is subscribed to bot
        cached_preferences: List of normalized embedding vectors [[0.1, 0.2, ...], ...]
                           Vectors are L2-normalized for efficient cosine similarity
                           calculation via dot product.
        cached_avoidances: List of normalized negative vectors (dislikes)
        created_at: Account creation timestamp
        updated_at: Last activity timestamp
    """

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(BigInteger, unique=True, index=True, nullable=False)
    username: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_subscribed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    likes_count: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    flood_control_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    filter_non_russian: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Cached preference vectors - stored as JSON list of lists
    # Each inner list is a normalized embedding vector
    # Example: [[0.1, 0.2, ...], [0.3, 0.4, ...]]
    cached_preferences: Mapped[list[Any] | None] = mapped_column(JSON, nullable=True, default=list)
    cached_avoidances: Mapped[list[Any] | None] = mapped_column(JSON, nullable=True, default=list)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    last_feed_requested_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Relationships
    messages: Mapped[list["Message"]] = relationship(
        "Message",
        back_populates="user",
        lazy="selectin",
    )
    subscriptions: Mapped[list["Subscription"]] = relationship(
        "Subscription",
        back_populates="user",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<User(id={self.id}, user_id={self.user_id}, username={self.username})>"


class Source(Base):
    """
    News source (Telegram channel or chat).

    Attributes:
        source_id: Telegram chat/channel ID (nullable until resolved)
        title: Channel/chat title
        username: Channel username (if public, unique)
        is_active: Whether source is being monitored
        priority: Source priority for ranking (higher = more important)
    """

    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    source_id: Mapped[int | None] = mapped_column(
        BigInteger, unique=True, index=True, nullable=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    username: Mapped[str | None] = mapped_column(
        String(255), unique=True, index=True, nullable=True
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    priority: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    type: Mapped[str] = mapped_column(String(50), default="telegram", nullable=False)
    feed_url: Mapped[str | None] = mapped_column(String(500), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    messages: Mapped[list["Message"]] = relationship(
        "Message",
        back_populates="source",
        lazy="selectin",
    )
    subscriptions: Mapped[list["Subscription"]] = relationship(
        "Subscription",
        back_populates="source",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return f"<Source(id={self.id}, title={self.title}, username={self.username}, type={self.type})>"


class Subscription(Base):
    """
    Mapping between users and the specific sources they subscribe to.
    """

    __tablename__ = "subscriptions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_fk: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    source_fk: Mapped[int] = mapped_column(
        ForeignKey("sources.id", ondelete="CASCADE"), nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="subscriptions")
    source: Mapped["Source"] = relationship("Source", back_populates="subscriptions")

    # Unique constraint to prevent duplicate subscriptions
    __table_args__ = (Index("ix_subscriptions_user_source", "user_fk", "source_fk", unique=True),)

    def __repr__(self) -> str:
        return f"<Subscription(user_id={self.user_fk}, source_id={self.source_fk})>"


class Message(Base):
    """
    Ingested message model.

    Attributes:
        message_id: Telegram message ID
        source_id: Foreign key to Source
        user_id: Foreign key to User (who saved/interacted)
        content: Message text content
        content_hash: SHA256 hash for deduplication (unique index)
        spam_score: Calculated spam/ad score (0.0 - 1.0)
        is_spam: Whether message was classified as spam
        embedding_id: Reference to vector in ChromaDB (if stored)
        extra_data: Additional message metadata (JSON)
    """

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    message_id: Mapped[int] = mapped_column(BigInteger, nullable=False)

    # Foreign keys
    source_fk: Mapped[int | None] = mapped_column(
        ForeignKey("sources.id", ondelete="SET NULL"),
        nullable=True,
    )
    user_fk: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Content
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(
        String(64),  # SHA256 hex length
        unique=True,
        index=True,
        nullable=False,
    )

    # Scoring
    spam_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_spam: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    meme_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    content_type: Mapped[str] = mapped_column(String(50), default="text", nullable=False)

    # Vector reference
    embedding_id: Mapped[str | None] = mapped_column(String(255), nullable=True)

    # Extra data (can't use 'metadata' - reserved by SQLAlchemy)
    extra_data: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # Photo data
    photo_data: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    photo_count: Mapped[int] = mapped_column(default=0, server_default="0", nullable=False)
    photo_size: Mapped[int] = mapped_column(default=0, server_default="0", nullable=False)
    photo_oversized: Mapped[bool] = mapped_column(default=False, server_default="0", nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    source: Mapped["Source | None"] = relationship(
        "Source",
        back_populates="messages",
        lazy="joined",
    )
    user: Mapped["User | None"] = relationship(
        "User",
        back_populates="messages",
        lazy="joined",
    )

    # Indexes
    __table_args__ = (
        Index("ix_messages_source_created", "source_fk", "created_at"),
        Index("ix_messages_spam", "is_spam", "created_at"),
    )

    def __repr__(self) -> str:
        return f"<Message(id={self.id}, hash={self.content_hash[:8]}...)>"


class RSSOffset(Base):
    """
    RSS offset tracking for channels/feeds.

    Tracks the last processed post ID/date for each feed to avoid duplicates.
    """

    __tablename__ = "rss_offsets"

    channel_username: Mapped[str] = mapped_column(String(255), primary_key=True, nullable=False)
    last_post_id: Mapped[str] = mapped_column(String(255), nullable=False)
    last_published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:
        return f"<RSSOffset(channel={self.channel_username}, last_id={self.last_post_id})>"


class ModelPrediction(Base):
    """
    ML model predictions for posts.

    Attributes:
        prediction_id: Primary Key
        post_id: FK to Message
        model_version: Version of the used model
        p_ad: Probability of being an ad (0.0 - 1.0)
    """

    __tablename__ = "model_predictions"

    prediction_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    post_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), nullable=False
    )
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)
    p_ad: Mapped[float] = mapped_column(Float, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    message: Mapped["Message"] = relationship("Message")

    def __repr__(self) -> str:
        return f"<ModelPrediction(id={self.prediction_id}, post={self.post_id}, p_ad={self.p_ad})>"


class UserAction(Base):
    """
    Admin actions/labels for posts.

    Attributes:
        action_id: Primary Key
        post_id: FK to Message
        user_id: Admin ID
        label: "ad" or "not_ad"
        model_confidence: p_ad at the time of action
    """

    __tablename__ = "user_actions"

    action_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    post_id: Mapped[int] = mapped_column(
        ForeignKey("messages.id", ondelete="CASCADE"), nullable=False
    )
    user_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    label: Mapped[str] = mapped_column(String(20), nullable=False)  # "ad" | "not_ad"

    model_version: Mapped[str | None] = mapped_column(String(50), nullable=True)
    model_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    message: Mapped["Message"] = relationship("Message")

    def __repr__(self) -> str:
        return f"<UserAction(id={self.action_id}, label={self.label}, user={self.user_id})>"


__all__ = ["Base", "User", "Source", "Message", "RSSOffset", "ModelPrediction", "UserAction"]
