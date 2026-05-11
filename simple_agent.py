"""
Router -> calc (PAL) | weather | model.
One `model` node: plain chat if last msg is Human; if last is ToolMessage, echo tool text (code+output) + short Russian summary.
"""
from __future__ import annotations

import builtins
import io
import json
import math
import os
import re
import contextlib
from functools import lru_cache
from pathlib import Path
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from typing_extensions import NotRequired, TypedDict


BASE_URL = os.environ.get("LLAMA_OPENAI_BASE", "http://127.0.0.1:8081/v1")
MODEL_NAME = os.environ.get("LLAMA_OPENAI_MODEL", "qwen")
_ROOT = Path(__file__).resolve().parent
_GRAMMAR_FILE = Path(os.environ.get("ROUTER_GRAMMAR_FILE", str(_ROOT / "tools_schema.gbnf")))

# Minimal builtins for PAL exec (no import, no open, no subprocess).
_SAFE_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "float",
    "int",
    "isinstance",
    "len",
    "list",
    "max",
    "min",
    "pow",
    "print",
    "range",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "True",
    "False",
    "None",
)
_SAFE_BUILTINS = {n: getattr(builtins, n) for n in _SAFE_NAMES}


class AgentState(TypedDict):
    messages: list
    router_payload: NotRequired[dict]


def _llm(*, temperature: float = 0.2, extra_body: dict | None = None) -> ChatOpenAI:
    kwargs: dict = {
        "base_url": BASE_URL,
        "api_key": os.environ.get("OPENAI_API_KEY", "not-needed"),
        "model": MODEL_NAME,
        "temperature": temperature,
    }
    if extra_body:
        kwargs["extra_body"] = extra_body
    return ChatOpenAI(**kwargs)


@lru_cache(maxsize=1)
def _router_grammar_text() -> str:
    return _GRAMMAR_FILE.read_text(encoding="utf-8")


@tool
def get_weather(city: str) -> str:
    """Weather stub."""
    return f"Погода в {city}: солнечно, +20°C"


@tool
def answer_general(user_message: str) -> str:
    """Direct chat answer (no PAL)."""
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


# --- PAL: prompt, extract, exec ---

PAL_SYSTEM = """You solve the user's math / calculation question using Python only.
Rules:
- Write SHORT code. Wrap the full program ONLY between these exact tags:
  <python_code>
  ... your code ...
  </python_code>
- Use print(...) to show the final numeric or text answer.
- No file I/O, no network, no os/subprocess/sys. Only math and basic arithmetic.
- Prefer the `math` module (already available as `math`).
"""


def extract_python_code(raw: str) -> str | None:
    """Pull code from <python_code> block, else fenced ```python ...```."""
    m = re.search(r"<python_code>\s*([\s\S]*?)\s*</python_code>", raw, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"```python\s*([\s\S]*?)\s*```", raw, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


def run_pal_code(code: str) -> str:
    """Run generated code with tight globals; capture stdout."""
    bad = (
        "import os",
        "import subprocess",
        "import sys",
        "__import__",
        "open(",
        "exec(",
        "eval(",
        "compile(",
        "input(",
    )
    low = code.lower()
    for b in bad:
        if b in low:
            return f"Blocked pattern in code: {b!r}"

    glo = {"__builtins__": _SAFE_BUILTINS, "math": math}
    loc: dict = {}
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, glo, loc)
    except Exception as e:
        return f"Python error: {type(e).__name__}: {e}"
    out = buf.getvalue().strip()
    return out if out else "(no output: use print(result) in your code)"


def _last_human_text(state: AgentState) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            c = m.content
            return c if isinstance(c, str) else str(c)
    return ""


def _parse_router_json(raw: str) -> dict:
    s = raw.strip()
    if "```" in s:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, re.IGNORECASE)
        if m:
            s = m.group(1).strip()
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1 and end > start:
        s = s[start : end + 1]
    data = json.loads(s)
    if not isinstance(data, dict):
        raise ValueError("router JSON must be an object")
    return data


def router_node(state: AgentState) -> AgentState:
    text = _last_human_text(state)
    router_llm = _llm(temperature=0.0, extra_body={"grammar": _router_grammar_text()})
    sys = SystemMessage(
        content=(
            "Ты только классификатор. Верни один JSON по грамматике, без текста вокруг.\n"
            "get_answer — обычный разговор, вопросы, приветствия.\n"
            "calculate — числа, вычисления, формулы, «сколько будет», проценты и т.п.\n"
            "get_weather — вопрос про погоду в городе/регионе.\n"
            "В arguments.query помести исходную фразу пользователя целиком."
        )
    )
    out = router_llm.invoke([sys, HumanMessage(content=text)])
    raw = out.content if isinstance(out.content, str) else str(out.content)
    try:
        payload = _parse_router_json(raw)
    except (json.JSONDecodeError, ValueError, TypeError):
        payload = {"tool": "get_answer", "arguments": {"query": text}}
    tool = payload.get("tool")
    if tool not in ("get_answer", "calculate", "get_weather"):
        payload = {"tool": "get_answer", "arguments": {"query": text}}
    return {"router_payload": payload}


def route_from_payload(state: AgentState) -> Literal["calc", "model", "weather"]:
    t = (state.get("router_payload") or {}).get("tool")
    if t == "calculate":
        return "calc"
    if t == "get_weather":
        return "weather"
    return "model"


def _query_from_router(state: AgentState) -> str:
    q = (state.get("router_payload") or {}).get("arguments", {}).get("query")
    if isinstance(q, str) and q.strip():
        return q.strip()
    return _last_human_text(state)


def calc_node(state: AgentState) -> AgentState:
    """PAL: LLM -> extract code -> exec -> ToolMessage with code + stdout for the user."""
    q = _query_from_router(state)
    pal_llm = _llm(temperature=0.1)
    out = pal_llm.invoke(
        [
            SystemMessage(content=PAL_SYSTEM),
            HumanMessage(content=q),
        ]
    )
    raw = out.content if isinstance(out.content, str) else str(out.content)
    code = extract_python_code(raw)
    if not code:
        body = "### Generated Python\n(not found)\n\n### Raw model (trimmed)\n" + raw[:1200]
    else:
        run_out = run_pal_code(code)
        body = (
            "### Generated Python\n"
            f"```python\n{code}\n```\n\n"
            "### Program output\n"
            f"{run_out}\n"
        )
    return {
        "messages": state["messages"]
        + [ToolMessage(content=body, tool_call_id="pal-1", name="pal_exec")]
    }


def model_node(state: AgentState) -> AgentState:
    """Same node: direct chat, or wrap last tool line (weather / PAL) with a short Russian note."""
    msgs = state["messages"]
    last = msgs[-1]
    if isinstance(last, ToolMessage):
        # User-visible block is already in ToolMessage (Python + output for PAL).
        human = _last_human_text(state)
        sys = SystemMessage(
            content=(
                "Reply ONLY with 1-2 short sentences in Russian. "
                "Interpret the tool/PAL result for the user. Do NOT repeat code blocks or fenced markdown."
            )
        )
        out = _llm(temperature=0.25).invoke(
            [sys, HumanMessage(content=f"Вопрос пользователя:\n{human}\n\nТекст тула:\n{last.content}")]
        )
        note = out.content if isinstance(out.content, str) else str(out.content)
        full = f"{last.content}\n\n**Кратко:** {note.strip()}"
        return {"messages": msgs + [AIMessage(content=full)]}
    text = _query_from_router(state)
    result = answer_general.invoke({"user_message": text})
    return {"messages": msgs + [AIMessage(content=result)]}


def call_weather(state: AgentState) -> AgentState:
    text = _query_from_router(state)
    result = get_weather.invoke({"city": text})
    return {
        "messages": state["messages"]
        + [ToolMessage(content=result, tool_call_id="wx-1", name="get_weather")]
    }


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router", router_node)
    g.add_node("calc", calc_node)
    g.add_node("model", model_node)
    g.add_node("weather", call_weather)
    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        route_from_payload,
        {"calc": "calc", "model": "model", "weather": "weather"},
    )
    g.add_edge("calc", "model")
    g.add_edge("model", END)
    g.add_edge("weather", "model")
    return g.compile()


def main() -> None:
    import argparse
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    p = argparse.ArgumentParser(
        description="Ask in console if no CLI arg.",
    )
    p.add_argument(
        "question",
        nargs="?",
        default=None,
        help="One line question; else prompt()",
    )
    p.add_argument(
        "--show-router-json",
        action="store_true",
        help="Print router JSON before final reply",
    )
    args = p.parse_args()
    question = (args.question or "").strip()
    if not question:
        question = input("Ваш вопрос: ").strip()
    if not question:
        print("Вопрос пустой — завершение.")
        return

    app = build_graph()
    out = app.invoke({"messages": [HumanMessage(content=question)]})
    if args.show_router_json:
        print(json.dumps(out.get("router_payload"), ensure_ascii=False, indent=2))
    final = out["messages"][-1]
    if isinstance(final, AIMessage):
        print(final.content)
    elif isinstance(final, ToolMessage):
        print(final.content)
    else:
        print(final)


if __name__ == "__main__":
    main()
