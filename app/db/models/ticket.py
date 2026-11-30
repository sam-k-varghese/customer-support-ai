
import enum
import secrets
from datetime import datetime

from sqlalchemy import (
    String,
    Text,
    DateTime,
    Enum,
)
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func

from app.db.base import Base


def generate_ticket_id() -> str:
    """Generates a realistic support ticket ID, e.g. TCK-20261130-4821"""
    date_str = datetime.now().strftime("%Y%m%d")
    random_suffix = f"{secrets.randbelow(9000) + 1000}"
    return f"TCK-{date_str}-{random_suffix}"


class TicketStatus(str, enum.Enum):
    OPEN = "open"
    ANALYZING = "analyzing"
    WAITING_FOR_REVIEW = "waiting_for_review"
    APPROVED = "approved"
    RESOLVED = "resolved"
    REJECTED = "rejected"
    ESCALATED = "escalated"


class TicketPriority(str, enum.Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TicketCategory(str, enum.Enum):
    BILLING = "billing"
    TECHNICAL = "technical"
    ACCOUNT = "account"
    SHIPPING = "shipping"
    REFUND = "refund"
    GENERAL = "general"


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[str] = mapped_column(
        String(32),
        primary_key=True,
        default=generate_ticket_id,
        index=True,
    )

    customer_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    customer_email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
    )

    subject: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    description: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    status: Mapped[TicketStatus] = mapped_column(
        Enum(TicketStatus),
        default=TicketStatus.OPEN,
        nullable=False,
    )

    category: Mapped[TicketCategory | None] = mapped_column(
        Enum(TicketCategory),
        nullable=True,
    )

    priority: Mapped[TicketPriority | None] = mapped_column(
        Enum(TicketPriority),
        nullable=True,
    )

    sentiment: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
    )

    ai_summary: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    created_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[DateTime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
