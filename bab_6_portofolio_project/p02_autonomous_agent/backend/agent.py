from __future__ import annotations

import json
import os
import operator
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from backend.tools import TOOL_FUNCTIONS, TOOL_SCHEMAS

load_dotenv()

SYSTEM_PROMPT = """You are an autonomous AI research and productivity agent.
You have access to the following tools:
- calculator: Evaluate mathematical expressions safely.
- python_repl: Execute Python code for data processing, logic, or simulations.
- web_search: Search the web for factual definitions or general knowledge.
- get_datetime: Get the current local date and time.
- save_note: Save important findings or summaries to a local file.

Think step-by-step. Use tools whenever needed to get accurate facts or computations.
Once you have enough information, provide a clear, well-structured final answer."""

MAX_ITERATIONS = 8


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    iterations: int


def get_llm(model: str = "openai/gpt-4o-mini"):
    """Inisialisasi LLM OpenRouter dengan tool binding."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY tidak ditemukan di file .env")

    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.2,
    )
    return llm.bind_tools(TOOL_SCHEMAS)


def llm_node(state: AgentState) -> dict:
    """Node penalaran: memanggil LLM untuk memutuskan langkah/tool berikutnya."""
    llm_with_tools = get_llm()
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {
        "messages": [response],
        "iterations": state.get("iterations", 0) + 1,
    }


def tools_node(state: AgentState) -> dict:
    """Node eksekusi: menjalankan tool yang diminta oleh LLM."""
    last_message = state["messages"][-1]
    tool_outputs: list[ToolMessage] = []

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        for tc in last_message.tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_id = tc["id"]

            func = TOOL_FUNCTIONS.get(tool_name)
            if func:
                try:
                    result = func(**tool_args)
                except Exception as e:
                    result = f"Error executing {tool_name}: {str(e)}"
            else:
                result = f"Error: Tool '{tool_name}' not found."

            tool_outputs.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_id,
                    name=tool_name,
                )
            )

    return {"messages": tool_outputs}


def should_continue(state: AgentState) -> str:
    """Routing kondisional: lanjut ke tools atau berhenti."""
    if state.get("iterations", 0) >= MAX_ITERATIONS:
        return END

    last_message = state["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"
    return END


def build_agent():
    """Membangun dan mengompilasi graph LangGraph dengan MemorySaver."""
    workflow = StateGraph(AgentState)

    workflow.add_node("llm", llm_node)
    workflow.add_node("tools", tools_node)

    workflow.add_edge(START, "llm")
    workflow.add_conditional_edges(
        "llm",
        should_continue,
        {
            "tools": "tools",
            END: END,
        },
    )
    workflow.add_edge("tools", "llm")

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)


# Instance global agent yang siap dipakai oleh FastAPI
agent_executor = build_agent()
