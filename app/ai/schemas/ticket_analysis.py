from typing import Literal

from pydantic import BaseModel, Field

from app.db.models.ticket import TicketCategory, TicketPriority


class TicketAnalysis(BaseModel):
    """Complete structured analysis returned for a support ticket."""

    category: TicketCategory = Field(description="The best matching ticket category.")
    priority: TicketPriority = Field(description="The urgency level of the ticket.")
    sentiment: Literal["positive", "neutral", "negative", "frustrated"] = Field(
        description="The customer's expressed sentiment."
    )
    summary: str = Field(description="A concise summary based only on the ticket content.")
    recommended_action: str = Field(
        description="A concise next step for the support team. Do not claim an action was already taken."
    )


class TicketClassification(BaseModel):
    """Category and priority prediction for a support ticket."""

    category: TicketCategory = Field(description="The best matching ticket category.")
    priority: TicketPriority = Field(description="The urgency level of the ticket.")


class TicketSentiment(BaseModel):
    """Sentiment label predicted from a support ticket."""

    sentiment: Literal["positive", "neutral", "negative", "frustrated"] = Field(
        description="The customer's expressed sentiment."
    )
