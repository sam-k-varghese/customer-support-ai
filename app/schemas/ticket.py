
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.db.models.ticket import (
    TicketStatus,
    TicketCategory,
    TicketPriority,
)


class TicketCreate(BaseModel):
    customer_name: str
    customer_email: EmailStr
    subject: str
    description: str


class TicketUpdate(BaseModel):
    customer_name: str | None = Field(default=None, min_length=1, max_length=100)
    customer_email: EmailStr | None = None
    subject: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, min_length=1)
    status: TicketStatus | None = None


class TicketResponse(BaseModel):
    id: str
    customer_name: str
    customer_email: EmailStr
    subject: str
    description: str

    status: TicketStatus
    category: TicketCategory | None
    priority: TicketPriority | None
    sentiment: str | None
    ai_summary: str | None

    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
