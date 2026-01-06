from src.prompts import get_intent_classification_prompt, get_chat_prompt_template
from langchain_core.messages import SystemMessage


def test_intent_prompt_includes_examples():
    tpl = get_intent_classification_prompt()
    msgs = tpl.invoke({"user_input":"Hi", "conversation_history":""}).to_messages()
    # first is system message
    assert isinstance(msgs[0], SystemMessage)
    s = msgs[0].content
    assert "Examples:" in s
    assert "INV-002" in s  # example

def test_calculation_prompt_forces_tool_usage():
    tpl = get_chat_prompt_template("calculation")
    msgs = tpl.invoke({"input": "Compute total", "chat_history": []}).to_messages()
    assert isinstance(msgs[0], SystemMessage)
    s = msgs[0].content
    assert "Use the calculator tool" in s
    assert "document_reader tool" in s
