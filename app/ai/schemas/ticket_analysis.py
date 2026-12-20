from typing import Literal

from pydantic import BaseModel, Field

from app.db.models.ticket import TicketCategory, TicketPriority


class TicketEntity(BaseModel):
    """A relevant value explicitly present in the ticket text."""

    name: str = Field(description="Entity kind, for example order_id, product, or date.")
    value: str = Field(description="The exact or minimally normalized value from the ticket.")


class TicketRoutingRecommendation(BaseModel):
    """Suggested destination for human support staff to review."""

    queue: Literal[
        "billing",
        "technical_support",
        "account_support",
        "shipping",
        "refunds",
        "general_support",
        "urgent_review",
    ] = Field(description="The support queue that should review this ticket.")
    reason: str = Field(description="Briefly explain the recommendation using ticket evidence.")


class TicketAnalysis(BaseModel):
    """Combined structured analysis returned for a support ticket."""

    category: TicketCategory = Field(description="The best matching ticket category.")
    priority: TicketPriority = Field(description="The urgency level of the ticket.")
    sentiment: Literal["positive", "neutral", "negative", "frustrated"] = Field(
        description="The customer's expressed sentiment."
    )
    intent: Literal[
        "request_information",
        "report_problem",
        "request_refund",
        "change_account",
        "check_order",
        "other",
    ] = Field(description="The main thing the customer wants support to do.")
    entities: list[TicketEntity] = Field(
        description="Important entities explicitly mentioned in the ticket, such as order IDs, product names, or dates. Use an empty list if none are present."
    )
    summary: str = Field(description="A concise summary based only on the ticket content.")
    routing: TicketRoutingRecommendation = Field(
        description="Suggested support queue and reason. This is a recommendation, not an action already taken."
    )
    analysis_status: Literal["complete", "needs_review"] = Field(
        default="complete",
        description="Whether AI analysis completed or a human review is required because analysis failed.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Warnings about incomplete analysis. Empty when analysis completed normally.",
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


class TicketIntent(BaseModel):
    """The main outcome the customer is asking support to provide."""

    intent: Literal[
        "request_information",
        "report_problem",
        "request_refund",
        "change_account",
        "check_order",
        "other",
    ]


class TicketEntityExtraction(BaseModel):
    """Relevant entities explicitly mentioned in the ticket."""

    entities: list[TicketEntity] = Field(
        description="Use an empty list when no relevant entity is explicitly mentioned."
    )


class TicketSummary(BaseModel):
    """Concise summary of the customer's issue."""

    summary: str = Field(description="Summarize only information present in the ticket.")
