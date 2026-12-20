# LangChain Phase 1: Learn by Building

A beginner-friendly guide to the LangChain concepts used in the Customer Support Intelligence Platform

## What you will learn

By the end, you should be able to explain how a chat model, prompts, structured output, and LangChain runnables work together. You will also know how to call a chain once, asynchronously, in a batch, and as a stream. The examples use support tickets, but the same ideas apply to email triage, product feedback, and document review.

## 1. What LangChain does

A language model can read and write text, but an application needs predictable inputs and outputs around it. LangChain provides reusable pieces for connecting prompts, models, parsers, and application code. These connected pieces are called a chain or runnable pipeline.

Think of a restaurant kitchen. The prompt is the order ticket, the model is the cook, and structured output is the plating standard. A pipeline connects those steps so every order follows the same process.

In this project the path is: ticket subject and description → prompt messages → Google chat model → Pydantic-validated analysis.

## 2. Chat models and model configuration

A chat model accepts messages and generates a response. A model provider hosts the model; the app calls that provider over its API. In `app/ai/model_factory.py`, `init_chat_model` configures the provider, model name, API key, temperature, timeout, and retry count.

```python
from langchain.chat_models import init_chat_model
from app.core.config import settings

model = init_chat_model(
    model=f"google_genai:{settings.llm_model}",
    api_key=settings.google_api_key,
    temperature=settings.llm_temperature,
    timeout=30,
    max_retries=2,
)
```

The API key authenticates the application. The timeout limits how long a request can wait. Retries can repeat a failed request within the configured limit. Temperature controls randomness: lower values tend to produce more consistent wording; it does not guarantee correctness. A real-life analogy is choosing the same specialist, setting a time limit for their response, and deciding how much variation is acceptable in their wording.

Keep secrets in environment configuration, never in source code. The model factory centralizes setup so chains use the same configuration.

## 3. Messages and chat prompts

Chat prompts are made from messages with roles. A system message gives the model its job and constraints. A human message contains the request or data to process. Separating these roles makes the prompt easier to understand and maintain.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify the support ticket. Do not invent facts."),
    ("human", "Subject: {subject}\nDescription: {description}"),
])
```

`{subject}` and `{description}` are template variables. At runtime, the caller supplies their values. Imagine a reusable paper form with blank spaces: the instructions stay fixed while each customer's details fill the blanks. This is safer and clearer than building a large prompt with string concatenation.

## 4. Pydantic structured output

A plain text response is flexible but hard for software to depend on. The model might write `Priority: high`, `priority = High`, or extra explanation. Structured output asks the model integration to return fields matching a schema. Pydantic validates the result and gives the application typed Python values.

```python
from pydantic import BaseModel, Field
from typing import Literal

class TicketSentiment(BaseModel):
    sentiment: Literal["positive", "neutral", "negative", "frustrated"] = Field(
        description="The customer's expressed sentiment."
    )
```

Then bind the schema to the model:

```python
sentiment_chain = prompt | model.with_structured_output(TicketSentiment)
result = sentiment_chain.invoke({"subject": "...", "description": "..."})
print(result.sentiment)
```

The schema acts like a form with a fixed set of fields and allowed choices. `Literal` limits sentiment to the listed labels. The project reuses ticket category and priority enums so the AI cannot return a category that the database model does not recognize. Pydantic checks the returned structure; it does not prove that the model's judgment is factually right. Human review and downstream rules still matter.

The project keeps these AI result types under `app/ai/schemas/`, separate from SQLAlchemy database tables and HTTP API schemas. This separation helps each model answer one question: what is stored, what the API accepts/returns, or what the model should produce?

## 5. Runnable chains and the pipe operator

A runnable is a LangChain component that accepts input and produces output. Prompts, chat models, and structured-output model wrappers can all be runnables. The `|` operator connects compatible components into a `RunnableSequence`.

```python
analysis_chain = prompt | model.with_structured_output(TicketAnalysis)
```

Read this from left to right: format the prompt from input values, send those messages to the model, and turn the model response into a `TicketAnalysis`. It is like an assembly line: each station receives the previous station's output. This style is called LCEL, the LangChain Expression Language.

Keep intermediate stages compatible. The prompt expects a dictionary containing `subject` and `description`; it creates chat messages; the model wrapper returns a Pydantic result. A chain's input and output types are useful documentation for the next developer.

## 6. `invoke()` for one ticket

`invoke()` runs a chain once and waits until it has a result.

```python
result = analysis_chain.invoke({
    "subject": "Payment taken, no order confirmation",
    "description": "The payment left my account but I have no confirmation email.",
})
```

This fits a simple script or a synchronous request path. The returned result is a `TicketAnalysis` object, so code can access `result.category`, `result.priority`, and `result.summary` instead of parsing a block of prose. Everyday example: ask a specialist to review one customer email and wait for the completed assessment.

## 7. `ainvoke()` for async applications

`ainvoke()` is the asynchronous counterpart to `invoke()`. Call it with `await` from an async function.

```python
async def analyze_one(chain, ticket: dict[str, str]):
    return await chain.ainvoke(ticket)
```

While awaiting a network response, an async server can work on other requests rather than blocking that event-loop task. It does not make the model response itself instant, and it still consumes provider capacity. Use it in an async execution path; avoid calling `asyncio.run()` from inside an already-running event loop.

Real-life comparison: while one support request waits for an external specialist, the coordinator can handle another request. In a synchronous flow, that worker waits idle.

## 8. `batch()` for multiple inputs

`batch()` accepts a list of inputs and returns a list of outputs in corresponding order.

```python
results = analysis_chain.batch([
    {"subject": "Cannot sign in", "description": "Reset link expires."},
    {"subject": "Payment issue", "description": "Charged twice for one order."},
])
```

This is useful for processing a queue or a small data set. Batch execution may use concurrency depending on the runnable and configuration; it does not mean the provider has one special request that guarantees lower cost. For large workloads, configure limits, handle rate limits, and process manageable chunks. Everyday example: classify a tray of incoming emails rather than manually starting each classification one by one.

## 9. `stream()` for incremental output

`stream()` yields output as the runnable produces it.

```python
for chunk in analysis_chain.stream(ticket):
    print(chunk)
```

Streaming can make an interface feel responsive by showing text before the complete answer is ready. Chunks are partial pieces, not necessarily complete results. With structured output, a provider may yield partial fields or one completed object; behavior depends on the model integration. Do not save a partial stream as a final ticket analysis. Validate and persist only when the completed output is available.

Everyday example: a typing indicator or live draft appears while an assistant writes. For the Phase 1 structured chain, streaming is primarily a learning demonstration; it is not yet the project's production streaming endpoint.

## 10. Separate chains for separate jobs

The project has a complete `TicketAnalysis` chain and focused classification and sentiment chains. Each focused chain has a schema describing exactly the fields it returns. This makes the components reusable: sentiment can be rerun without asking for a summary, and classification can be tested independently.

A class, `TicketAnalysisChains`, groups chain construction and methods that share a model. This is useful because the prompts and model configuration form one cohesive component. The Pydantic schemas remain separate because they describe data, not chain behavior.

## 11. How the pieces fit

```text
Python input dictionary
        ↓
ChatPromptTemplate formats system and human messages
        ↓
Chat model calls the configured provider
        ↓
with_structured_output(TicketAnalysis) validates the response
        ↓
Python code receives a TicketAnalysis object
```

For example, `analyze_ticket(subject, description)` prepares the ticket input, invokes the complete chain, and returns structured output. The chain itself does not write to PostgreSQL. Keeping AI analysis separate from persistence makes the pieces easier to understand and test.

## 12. Running the lab example safely

The lab file demonstrates chain methods. Calling a live chain can use provider quota and may incur charges. The main example invokes one analysis. The `demonstrate_chain_methods()` function is opt-in and exercises `ainvoke()`, `batch()`, and `stream()`.

Run the basic example from the project root:

```powershell
.\.venv\Scripts\python.exe -m app.langchain_lab.chains.test_ticket_analysis
```

To run the extra demonstrations, uncomment the `asyncio.run(demonstrate_chain_methods())` line in the lab file. That performs additional model calls. Keep this in a lab, not in application startup.

## 13. Common mistakes to avoid

- **Treating valid structure as truth:** Pydantic validates shape and allowed values, not factual correctness.
- **Sharing the wrong prompt role:** Put task rules in the system message and ticket text in the human message.
- **Forgetting template keys:** The input dictionary must contain every placeholder expected by the prompt.
- **Assuming async means unlimited concurrency:** Providers and your app still have rate and resource limits.
- **Treating stream chunks as final output:** Wait for completion before saving or acting.
- **Calling an LLM at import time in a larger app:** Build components through explicit application setup or dependency injection when appropriate; avoid doing network requests during import.
- **Mixing responsibilities:** Keep schemas, prompt/chain logic, API routes, and persistence in their respective modules.

## 14. Practice tasks

Try each task before looking at the expected result. Use the lab or a fake model when you want to avoid provider calls.

### Task 1: Add a channel field

Add a `channel` input such as email, chat, or web form to the prompt. Explain which values belong in the system instruction and which belong in the human message.

Expected result: the system message states how to use the channel, the human message contains `{channel}`, and every invocation supplies a `channel` key.

### Task 2: Restrict sentiment

Change the sentiment schema to allow only `positive`, `neutral`, `negative`, and `frustrated`. Try constructing it with `sentiment="angry"`.

Expected result: Pydantic rejects `angry` because it is outside the allowed labels. This proves the schema constraint, not that model classification is always correct.

### Task 3: Add a field description

Add a `customer_impact` string field to `TicketAnalysis` with a clear `Field(description=...)`.

Expected result: the schema documents the field for the model and validates that a string is returned. Consider whether the information should also be persisted in the database before using it in production.

### Task 4: Call a chain asynchronously

Write an async function that calls `analysis_chain.ainvoke()` with one ticket.

Expected result: the function uses `await`; its caller is also async or uses `asyncio.run()` only from a normal script entry point.

### Task 5: Process a batch

Provide three ticket dictionaries to `batch()` and print each result with its matching subject.

Expected result: there are three results, in input order, each corresponding to one ticket. Add a concurrency limit before using this pattern at scale.

### Task 6: Observe streaming

Print each value from `analysis_chain.stream(ticket)` and note whether your provider yields partial fields or one final object.

Expected result: explain the observed behavior accurately and do not assume every provider streams structured output the same way.

### Task 7: Make a fake runnable

Create a small fake model or test double that returns a fixed valid `TicketAnalysis`. Inject it into `TicketAnalysisChains(chat_model=fake_model)`.

Expected result: the chain can be exercised without a real API key or model call, which makes deterministic tests faster and cheaper.

## 15. Quick glossary

**Chat model:** A model that accepts messages and returns a response.

**Prompt template:** Reusable instructions with named input placeholders.

**Pydantic schema:** A Python model defining and validating fields and types.

**Runnable:** A component that accepts input and produces output.

**Chain:** Connected runnables that perform a sequence of steps.

**LCEL pipe:** The `|` syntax used to connect runnables.

**Invoke:** Run once and wait for the result.

**Async / ainvoke:** Run through Python's asynchronous interface and await completion.

**Batch:** Run a list of inputs through a runnable and collect results.

**Stream:** Receive incremental output chunks from a runnable.

**Provider:** The service that hosts the model and answers API requests.

## Suggested next step

Keep this guide beside the project and revisit the relevant section while editing the chain. In Phase 2, these foundations will be used to combine multiple analysis tasks, route their results, validate failures, and add retries or fallbacks.
