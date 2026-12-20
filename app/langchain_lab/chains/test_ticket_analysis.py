
import asyncio

from app.ai.chains.ticket_analysis import analyze_ticket, ticket_analysis_chains


sample_tickets = [
    {
        "subject": "Payment deducted but order not placed",
        "description": (
            "I placed an order yesterday. The payment was deducted "
            "from my bank account, but I haven't received an order confirmation."
        ),
    },
    {
        "subject": "Unable to sign in",
        "description": "The password reset link expires before I can use it.",
    },
]


async def demonstrate_chain_methods() -> None:
    """Run ainvoke, batch, and stream examples (each makes model calls)."""
    first_ticket = sample_tickets[0]

    chain = ticket_analysis_chains.analysis_chain
    async_result = await chain.ainvoke(first_ticket)
    print("ainvoke:", async_result)

    batch_results = chain.batch(sample_tickets)
    print("batch:", batch_results)

    print("stream:")
    for chunk in chain.stream(first_ticket):
        print(chunk)


if __name__ == "__main__":
    print(analyze_ticket(**sample_tickets[0]))
    # Uncomment to demonstrate ainvoke(), batch(), and stream() calls.
    # asyncio.run(demonstrate_chain_methods())
