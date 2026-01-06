
from src.agent import create_workflow, AgentState
from src.tools import ToolLogger, get_all_tools
from src.retrieval import SimulatedRetriever
from src.schemas import UserIntent
from langchain_core.messages import HumanMessage

class MockLLM:
    """Minimal LLM mock that supports structured output for intent classification."""
    def bind_tools(self, tools):
        # The classify_intent node will not call bind_tools; returning self is safe.
        return self

    def with_structured_output(self, schema):
        # Return a small wrapper that, when invoked, returns a valid instance of the schema.
        class StructuredMock:
            def invoke(self_inner, prompt):
                # Route to END to avoid hitting tool-based agent nodes in this E2E test.
                return schema(intent_type="unknown", confidence=0.9, reasoning="mocked")
        return StructuredMock()

    def invoke(self, prompt):
        # Not used in this test path because we end at classify_intent -> END.
        return {}

def test_e2e_turn_updates_state():
    retriever = SimulatedRetriever()
    tools = get_all_tools(retriever, ToolLogger(logs_dir="./tmp_logs"))
    wf = create_workflow(MockLLM(), tools)

    initial: AgentState = {
        "messages": [HumanMessage(content="Which client is in CON-001?")],
        "user_input": "Which client is in CON-001?",
        "intent": None,
        "next_step": "classify_intent",
        "conversation_summary": "",
        "active_documents": [],
        "current_response": None,
        "tools_used": [],
        "session_id": "s1",
        "user_id": "u1",
        "actions_taken": [],
    }

    # Provide 'llm' and 'tools' in config as required by the workflow nodes.
    final = wf.invoke(
        initial,
        config={"configurable": {"thread_id": "s1", "llm": MockLLM(), "tools": tools}}
    )

    # Validate that classify_intent ran and the workflow reached END.
    assert "classify_intent" in final.get("actions_taken", [])
    # Since we routed to END, there should be no 'next_step'
    assert final.get("next_step") in (None, "end")
    # Intent should be present and of type 'unknown' (as mocked)
    intent = final.get("intent")
    assert intent is not None
    assert isinstance(intent, UserIntent)
    assert intent.intent_type == "unknown"
