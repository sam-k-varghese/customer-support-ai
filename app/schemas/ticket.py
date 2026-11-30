
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr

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
