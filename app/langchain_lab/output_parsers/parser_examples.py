"""Parser examples that run locally without calling an LLM."""

from pydantic import BaseModel, Field

from langchain_core.output_parsers import (
    JsonOutputParser,
    StrOutputParser,
)
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage


class ParsedTicketLabel(BaseModel):
    category: str = Field(description="A short ticket category label.")
    priority: str = Field(description="low, medium, high, or critical.")


def demonstrate_string_parser() -> str:
    """Extract plain text from a chat message, as StrOutputParser would."""
    parser = StrOutputParser()
    return parser.invoke(AIMessage(content="This is the model's text response."))


def demonstrate_json_parser() -> ParsedTicketLabel:
    """Parse JSON text and validate the resulting data with Pydantic."""
    parser = JsonOutputParser(pydantic_object=ParsedTicketLabel)
    raw_model_text = '{"category": "billing", "priority": "high"}'
    parsed_data = parser.invoke(raw_model_text)
    return ParsedTicketLabel.model_validate(parsed_data)


def demonstrate_parser_error() -> str:
    """Catch malformed JSON rather than letting a parser exception escape."""
    parser = JsonOutputParser(pydantic_object=ParsedTicketLabel)
    malformed_text = '{"category": "billing", "priority": high}'

    try:
        parser.invoke(malformed_text)
    except OutputParserException as exc:
        return f"Could not parse model output: {exc}"

    return "The output was valid JSON."


if __name__ == "__main__":
    print("String parser:", demonstrate_string_parser())
    print("JSON plus Pydantic:", demonstrate_json_parser())
    print("Parser error:", demonstrate_parser_error())
