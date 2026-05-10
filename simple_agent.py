"""
Минимальный LangGraph-агент: две тулы — обычный ответ через llama-server
или «42», если пользователь просит что-то посчитать.
"""
from __future__ import annotations

import os
import re
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict


BASE_URL = os.environ.get("LLAMA_OPENAI_BASE", "http://127.0.0.1:8081/v1")
MODEL_NAME = os.environ.get("LLAMA_OPENAI_MODEL", "qwen")


class AgentState(TypedDict):
    messages: list


def _llm() -> ChatOpenAI:
    return ChatOpenAI(
        base_url=BASE_URL,
        api_key=os.environ.get("OPENAI_API_KEY", "not-needed"),
        model=MODEL_NAME,
        temperature=0.2,
    )


@tool
def answer_general(user_message: str) -> str:
    """Ответить на обычный вопрос (не про вычисления и не про «посчитай»)."""
    out = _llm().invoke(
        [
            SystemMessage(
                content="Ты краткий помощник. Ответь по сути на русском, 1–3 предложения."
            ),
            HumanMessage(content=user_message),
        ]
    )
    if isinstance(out, AIMessage) and isinstance(out.content, str):
        return out.content
    return str(out.content)


@tool
def answer_calculation(user_message: str) -> str:
    """Если пользователь просит посчитать, вычислить, сложить числа и т.п. — верни ответ 42."""
    _ = user_message
    return "42"


CALC_HINTS = re.compile(
    r"(посчитай|вычисли|сколько\s+будет|сколько\s+это|"
    r"посчит|калькулятор|умнож|раздели|сложи|вычти|"
    r"\d\s*[\+\-\*\/]\s*\d|"
    r"calculate|compute|what\s+is\s+\d)",
    re.IGNORECASE | re.UNICODE,
)


def route_intent(state: AgentState) -> Literal["tools", "model"]:
    last = state["messages"][-1]
    if not isinstance(last, HumanMessage):
        return "model"
    text = last.content if isinstance(last.content, str) else str(last.content)
    if CALC_HINTS.search(text):
        return "tools"
    return "model"


def call_tools(state: AgentState) -> AgentState:
    last = state["messages"][-1]
    text = last.content if isinstance(last.content, str) else str(last.content)
    result = answer_calculation.invoke({"user_message": text})
    return {
        "messages": state["messages"]
        + [ToolMessage(content=result, tool_call_id="calc-1", name="answer_calculation")]
    }


def call_model(state: AgentState) -> AgentState:
    last = state["messages"][-1]
    text = last.content if isinstance(last.content, str) else str(last.content)
    result = answer_general.invoke({"user_message": text})
    return {"messages": state["messages"] + [AIMessage(content=result)]}


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("tools", call_tools)
    g.add_node("model", call_model)
    g.add_conditional_edges(START, route_intent, {"tools": "tools", "model": "model"})
    g.add_edge("tools", END)
    g.add_edge("model", END)
    return g.compile()


def main() -> None:
    import argparse
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?", default="Привет, как дела ? как тебя зовут")
    args = p.parse_args()
    app = build_graph()
    out = app.invoke({"messages": [HumanMessage(content=args.question)]})
    final = out["messages"][-1]
    if isinstance(final, AIMessage):
        print(final.content)
    elif isinstance(final, ToolMessage):
        print(final.content)
    else:
        print(final)


if __name__ == "__main__":
    main()
