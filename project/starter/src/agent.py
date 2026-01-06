from typing import TypedDict, Annotated, List, Dict, Any, Optional, Literal, Union

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent, tools_condition, ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
import re
import operator
from .schemas import (
    UserIntent, SessionState,
    AnswerResponse, SummarizationResponse, CalculationResponse, UpdateMemoryResponse
)
from .prompts import get_intent_classification_prompt, get_chat_prompt_template, MEMORY_SUMMARY_PROMPT


class AgentState(TypedDict):
    """
    The agent state object
    """
    # Current conversation
    user_input: Optional[str]
    messages: Annotated[List[BaseMessage], add_messages]

    # Intent and routing
    intent: Optional[UserIntent]
    next_step: str

    # Memory and context
    conversation_summary: str
    active_documents: Optional[List[str]]

    # Current task state
    current_response: Optional[Dict[str, Any]]
    tools_used: List[str]

    # Session management
    session_id: Optional[str]
    user_id: Optional[str]

    actions_taken: Annotated[List[str], operator.add]

def normalize_history(raw: List[Union[str, Dict, BaseMessage]]) -> List[BaseMessage]:
    """
    Convert raw history (strings/dicts/BaseMessage) to a list of BaseMessage.
    Accepts:
      - BaseMessage objects (returned as-is)
      - dicts like {"role": "human"|"ai"|"system", "content": "..."}
      - plain strings (assumed to be human messages)
    """
    history: List[BaseMessage] = []
    for item in raw or []:
        if isinstance(item, BaseMessage):
            history.append(item)
        elif isinstance(item, dict):
            role = item.get("role", "human").lower()
            content = item.get("content", "")
            if role == "system":
                history.append(SystemMessage(content=content))
            elif role in ("human", "user"):
                history.append(HumanMessage(content=content))
            elif role in ("ai", "assistant", "model"):
                history.append(AIMessage(content=content))
            else:
                # default to human if role is unknown
                history.append(HumanMessage(content=content))
        else:
            # plain string -> human
            history.append(HumanMessage(content=str(item)))
    return history

def message_to_dict(m: Union[BaseMessage, Dict[str, Any], str]) -> Dict[str, Any]:
    """Convert a BaseMessage (or dict/string) to a plain dict {role, content} for storage."""
    if isinstance(m, BaseMessage):
        # Map langchain roles to simple strings
        role = getattr(m, "type", None) or (
            "system" if isinstance(m, SystemMessage)
            else "human" if isinstance(m, HumanMessage)
            else "ai"
        )
        return {"role": role, "content": getattr(m, "content", str(m))}
    elif isinstance(m, dict):
        # assume already in {role, content} form
        return {"role": m.get("role", "human"), "content": m.get("content", "")}
    else:
        # plain string -> human
        return {"role": "human", "content": str(m)}

def invoke_react_agent(response_schema: type[BaseModel], messages: List[BaseMessage], llm, tools) -> (Dict[str, Any], List[str]):
    llm_with_tools = llm.bind_tools(
        tools
    )

    agent = create_react_agent(
        model=llm_with_tools,  # Use the bound model
        tools=tools,
        response_format=response_schema,
    )

    result = agent.invoke({"messages": messages})
    tools_used = [t.name for t in result.get("messages", []) if isinstance(t, ToolMessage)]

    return result, tools_used

# This function should classify the user's intent and set the next step in the workflow.
# Refer to README.md Task 2.2
def classify_intent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Classify user intent and update next_step. Also records that this
    function executed by appending "classify_intent" to actions_taken.
    """

    llm = config.get("configurable").get("llm")
    prompt_template = get_intent_classification_prompt()
    # # Normalize history to BaseMessage list
    # chat_history: List[BaseMessage] = normalize_history(state.get("messages", []))

    messages = state.get("messages", [])
    history_text = "\n".join(m.content for m in messages if getattr(m, "content", None))
    formatted_prompt = prompt_template.format(
        user_input=state["user_input"] or "",
        conversation_history=history_text
    )

    llm_structured = llm.with_structured_output(UserIntent)
    response = llm_structured.invoke(formatted_prompt)

    intent_to_node = {
        "qa": "qa_agent",
        "summarization": "summarization_agent",
        "calculation": "calculation_agent",
    }
    next_step = intent_to_node.get(response.intent_type, "end")

    print (f"Classified intent: {response.intent_type} with confidence {response.confidence}")

    return {
        "actions_taken": state["actions_taken"] + ["classify_intent"],
        "intent": response,
        "next_step": next_step,
    }


def qa_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle Q&A tasks and record the action.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("qa")
    
    # Normalize history to BaseMessage list
    chat_history: List[BaseMessage] = normalize_history(state.get("messages", []))
    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": chat_history,
    }).to_messages()

    result, tools_used = invoke_react_agent(AnswerResponse, messages, llm, tools)

    # after result obtained:
    if not result.get("messages"):
        # try to synthesize a message from structured output
        text = result.get("output") or result.get("response") or str(result)
        result_messages = [AIMessage(content=text)]
    else:
        result_messages = result.get("messages")

    # Persist-safe messages(dicts)
    storage_messages = [message_to_dict(m) for m in result_messages]
    return {
        "messages": result_messages,
        "message_for_storage": storage_messages,
        "actions_taken": state["actions_taken"] + ["qa_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }

def summarization_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle summarization tasks and record the action.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("summarization")

    # Normalize history to BaseMessage list
    chat_history: List[BaseMessage] = normalize_history(state.get("messages", []))
    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": chat_history,
    }).to_messages()

    result, tools_used = invoke_react_agent(SummarizationResponse, messages, llm, tools)

    # after result obtained:
    if not result.get("messages"):
        # try to synthesize a message from structured output
        text = result.get("output") or result.get("response") or str(result)
        result_messages = [AIMessage(content=text)]
    else:
        result_messages = result.get("messages")
    storage_messages = [message_to_dict(m) for m in result_messages]
    return {
        "messages": result_messages,
        "message_for_storage": storage_messages,
        "actions_taken": state["actions_taken"] + ["summarization_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }

def calculation_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle calculation tasks and record the action.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("calculation")

    # Normalize history to BaseMessage list
    chat_history: List[BaseMessage] = normalize_history(state.get("messages", []))
    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": chat_history,
    }).to_messages()

    result, tools_used = invoke_react_agent(CalculationResponse, messages, llm, tools)
    # after result obtained:
    if not result.get("messages"):
        # try to synthesize a message from structured output
        text = result.get("output") or result.get("response") or str(result)
        result_messages = [AIMessage(content=text)]
    else:
        result_messages = result.get("messages")
    storage_messages = [message_to_dict(m) for m in result_messages]
    return {
        "messages": result_messages,
        "message_for_storage": storage_messages,
        "actions_taken": state["actions_taken"] + ["calculation_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }

def update_memory(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Update conversation memory and record the action.
    """
    llm = config.get("configurable").get("llm")
    
    
    prompt_with_history = ChatPromptTemplate.from_messages([
        ("system", MEMORY_SUMMARY_PROMPT),
        MessagesPlaceholder("chat_history"),
    ])

    
    # Normalize history to BaseMessage list
    chat_history: List[BaseMessage] = normalize_history(state.get("messages", []))

    messages = prompt_with_history.invoke({
        "chat_history": chat_history,
    }).to_messages()

    structured_llm = llm.with_structured_output(UpdateMemoryResponse)

    response = structured_llm.invoke(messages)
    return {
        "actions_taken": state["actions_taken"] + ["update_memory"],  # ADD THIS
        "conversation_summary": response.summary,
        "document_ids": response.document_ids,
        "next_step": "end"
    }

def should_continue(state: AgentState) -> str:
    """Router function"""
    return state.get("next_step", "end")

def create_workflow(llm, tools):
        """
        Creates the LangGraph agents.
        Compiles the workflow with an InMemorySaver checkpointer to persist state.
        """
        workflow = StateGraph(AgentState)

        workflow.add_node("classify_intent", classify_intent)
        workflow.add_node("qa_agent", qa_agent)
        workflow.add_node("summarization_agent", summarization_agent)
        workflow.add_node("calculation_agent", calculation_agent)
        workflow.add_node("update_memory", update_memory)

        workflow.set_entry_point("classify_intent")
        workflow.add_conditional_edges(
            "classify_intent",
            should_continue,
            {
                "qa_agent": "qa_agent",
                "summarization_agent": "summarization_agent",
                "calculation_agent": "calculation_agent",
                "end": END
            }
        )
        workflow.add_edge("qa_agent", "update_memory")
        workflow.add_edge("summarization_agent", "update_memory")
        workflow.add_edge("calculation_agent", "update_memory")

        workflow.add_edge("update_memory", END)

        return workflow.compile(checkpointer=MemorySaver())