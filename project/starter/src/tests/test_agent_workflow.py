
from src.agent import create_workflow
from src.tools import ToolLogger, get_all_tools
from src.retrieval import SimulatedRetriever

class DummyLLM:
    """Minimal stand-in to satisfy compile-time; we won't invoke."""
    def bind_tools(self, tools):
        return self
    def with_structured_output(self, schema):
        return self
    def invoke(self, prompt):
        return {}

def test_workflow_compiles_with_checkpointer():
    llm = DummyLLM()
    retriever = SimulatedRetriever()
    tools = get_all_tools(retriever, ToolLogger(logs_dir="./tmp_logs"))
    wf = create_workflow(llm, tools)
    # Compiled workflow should have invoke and get_state attributes
    assert hasattr(wf, "invoke")
    assert hasattr(wf, "get_state")
