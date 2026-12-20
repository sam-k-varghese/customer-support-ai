from langchain_core.prompts import ChatPromptTemplate

from app.ai.model_factory import get_chat_model
from app.ai.schemas.ticket_analysis import (
    TicketAnalysis,
    TicketClassification,
    TicketSentiment,
)


TicketInput = dict[str, str]


class TicketAnalysisChains:
    """Build and expose focused structured-output chains for ticket analysis."""

    def __init__(self, chat_model=None) -> None:
        self._model = chat_model or get_chat_model()
        ticket_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You analyze customer support tickets for a support team.
Use only facts present in the supplied ticket. Do not invent customer, order, or policy details.
Choose the closest category and priority from the structured output schema.
Keep the summary and recommended action concise. The recommended action is advice, not a claim that work has already happened.""",
                ),
                ("human", "Subject:\n{subject}\n\nDescription:\n{description}"),
            ]
        )
        classification_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Classify the ticket using the category and priority schema."),
                ("human", "Subject: {subject}\nDescription: {description}"),
            ]
        )
        sentiment_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", "Classify the customer's sentiment using the schema. Do not infer facts beyond the ticket."),
                ("human", "Subject: {subject}\nDescription: {description}"),
            ]
        )
        self.analysis_chain = ticket_prompt | self._model.with_structured_output(TicketAnalysis)
        self.classification_chain = classification_prompt | self._model.with_structured_output(TicketClassification)
        self.sentiment_chain = sentiment_prompt | self._model.with_structured_output(TicketSentiment)

    @staticmethod
    def _ticket_input(subject: str, description: str) -> TicketInput:
        return {"subject": subject, "description": description}

    def analyze(self, subject: str, description: str) -> TicketAnalysis:
        """Return structured category, priority, sentiment, summary, and action."""
        return self.analysis_chain.invoke(self._ticket_input(subject, description))

    def classify(self, subject: str, description: str) -> TicketClassification:
        return self.classification_chain.invoke(self._ticket_input(subject, description))

    def analyze_sentiment(self, subject: str, description: str) -> TicketSentiment:
        return self.sentiment_chain.invoke(self._ticket_input(subject, description))


ticket_analysis_chains = TicketAnalysisChains()


def analyze_ticket(subject: str, description: str) -> TicketAnalysis:
    return ticket_analysis_chains.analyze(subject, description)


def classify_ticket(subject: str, description: str) -> TicketClassification:
    return ticket_analysis_chains.classify(subject, description)


def analyze_sentiment(subject: str, description: str) -> TicketSentiment:
    return ticket_analysis_chains.analyze_sentiment(subject, description)
