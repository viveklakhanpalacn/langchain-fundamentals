# Document Assistant (LangGraph + LangChain)
An intelligent document assistant built with LangChain and LangGraph that can:

- Answer questions about financial and healthcare documents
- Summarize documents and extract key points
- Perform safe and auditable calculations using tools
- Maintain conversational state and memory across turns

This project demonstrates **structured outputs**, **tool usage**, and **stateful workflows** using modern agent patterns.

## Project Overview
The system uses a multi‑node LangGraph workflow to route user requests based on intent:

### Intent
   - qa
   - summarization 
   - calculation
### Agent
   - Question–Answer Agent
   - Summarization Agent
   - Calculation Agent


**Each request is:**

Classified using a structured intent model
Routed to the correct agent node
Processed using tools when needed
Persisted with session memory

### Key Components
**LangGraphState**: State machine controlling agent execution </br>
**PydanticEnforces**: Enforces structured outputs </br>
**ToolsCalculator**: Calculator and document retrieval </br>
**MemorySaver**: Persists conversation state </br>
**Sessions**: Stored as JSON files per thread </br>

## Project Structure
project/
├── src/
│   ├── agent.py          # LangGraph workflow
│   ├── assistant.py      # Orchestrator + session mgmt
│   ├── schemas.py        # Pydantic models
│   ├── tools.py          # Calculator & document tools
│   ├── prompts.py        # Prompt templates
│   ├── retrieval.py      # Simulated document store
│   ├── tests/            # Pytest acceptance tests
│
├── sessions/             # Persistent session state
├── logs/                 # Tool usage logs
├── main.py               # CLI entry point
├── README.md

### Structured Output Enforcement
All LLM outputs are validated using **Pydantic schemas**.
If the LLM returns invalid data, execution fails fast.

## Tool Safety & Auditing

### Calculator Tool
- Uses AST allow‑list validation
- Supports only: + - * / % **
- Rejects variables, function calls, attributes
- Logs every usage with timestamp

## State & Memory Management
### What is stored?
- Conversation history 
- Active documents 
- Summary of prior turns 
- Actions taken per turn 

### How persistence works
- MemorySaver stores in‑memory workflow state
- Sessions are serialized to disk (/sessions/*.json)
- Conversation messages stored as dicts, not objects (Pydantic‑safe)
- Loaded state is normalized back into LangChain messages at runtime

This ensures:
✔ no serialization warnings
✔ recoverable sessions
✔ deterministic replay

## Testing & Validation
**Run the full test suite:** *pytest -q*

### Tests Include
- Schemas:  Type enforcement
- Tools: Safe calculator
- Prompts: Required instructions
- Workflow: Graph compilation
- E2E: State flow

## Implementation Decisions (Why This Design?)
- LangGraph: Explicit, testable control of agent routing
- Structured output: Prevents hallucinated schemas
- Tool usage: Transparent, auditable calculations
- AST validation: Prevents code injection
- Session JSON: Inspectable & persistent
- Dict-based memory: Avoids Pydantic serialization issues

## Future Improvements
- Swap simulated retriever with vector DB
- Add streaming responses
- Introduce async LLM calls
- UI/Chat frontend