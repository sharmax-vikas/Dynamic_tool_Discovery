from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableLambda
import requests
from langgraph.graph import END, StateGraph

from .llm import get_llm
from .registry import ToolRegistry


class AgentState(BaseModel):
    user_input: str
    selected_tool: Optional[str] = None
    tool_args: Dict[str, Any] = Field(default_factory=dict)
    tool_result: Optional[Dict[str, Any]] = None
    messages: List[Dict[str, str]] = Field(default_factory=list)


def _select_tool_node(registry: ToolRegistry):
    llm = get_llm(temperature=0)

    class Selection(BaseModel):
        tool_name: str
        args: Dict[str, Any]

    parser = JsonOutputParser(pydantic_object=Selection)

    def tool_summaries() -> str:
        items = []
        for name, tool in registry.list().items():
            desc = tool.description
            items.append({"name": name, "description": desc})
        return str(items)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a routing agent. Given the available tools and a user request, choose the single best tool and draft JSON args.\n"
                "Return only JSON conforming to the schema.",
            ),
            (
                "human",
                "Available tools: {tools}\n\nUser request: {question}\n\n{format_instructions}",
            ),
        ]
    )

    chain = (
        prompt
        | llm
        | parser
    )

    def _run(state: AgentState) -> AgentState:
        output = chain.invoke(
            {
                "tools": tool_summaries(),
                "question": state.user_input,
                "format_instructions": parser.get_format_instructions(),
            }
        )
        state.selected_tool = output["tool_name"]
        state.tool_args = output.get("args", {})
        return state

    return RunnableLambda(_run)


def _execute_tool_node(registry: ToolRegistry):
    def _normalize_args(tool_meta: Dict[str, Any], args: Dict[str, Any]) -> Dict[str, Any]:
        """Heuristic normalization for common APIs (e.g., Gemini REST).

        - Ensure path param 'model' is set (fallback to GEMINI_MODEL) and prefixed with 'models/'.
        - For generateContent, map 'prompt' or 'text' to the required 'body.contents' structure if missing.
        - For embedContent, map 'text' to 'body.content.parts'.
        """
        url_template = str(tool_meta.get("url_template", ""))
        base_url = str(registry.context.get("base_url", ""))
        method = str(tool_meta.get("method", "")).upper()

        # Only apply for Google Generative Language endpoints
        is_gemini = "generativelanguage.googleapis.com" in base_url or url_template.startswith("/v1beta/")
        if not is_gemini:
            return args

        normalized = dict(args)
        is_embed = url_template.endswith(":embedContent")

        # Handle model path parameter
        if "{model}" in url_template:
            import re
            preferred = os.getenv("GEMINI_MODEL")
            model_raw = normalized.get("model") or preferred or ("text-embedding-004" if is_embed else "gemini-2.5-flash")
            # Path parameter expects bare ID; strip resource prefix if present
            if str(model_raw).startswith("models/"):
                model_raw = str(model_raw).split("/", 1)[1]
            if is_embed:
                emb_pat = re.compile(r"^(text-embedding-004|embedding-004)(-latest)?$")
                if not emb_pat.match(str(model_raw)):
                    model_raw = "text-embedding-004"
            else:
                pattern = re.compile(r"^gemini-[0-9]+(\.[0-9]+)?-(flash|pro)(-.+)?$")
                if not pattern.match(str(model_raw)):
                    model_raw = "gemini-2.5-flash"
            # Use bare ID for path param {model}
            normalized["model"] = model_raw
            # Mirror into query for runner substitution safety
            q = normalized.get("query") if isinstance(normalized.get("query"), dict) else {}
            q["model"] = model_raw
            normalized["query"] = q

        # generateContent mapping
        if url_template.endswith(":generateContent") and method == "POST":
            body = normalized.get("body")
            if not isinstance(body, dict):
                # Map from 'prompt' or 'text' if present
                prompt = normalized.pop("prompt", None) or normalized.get("text")
                if prompt:
                    normalized["body"] = {
                        "contents": [
                            {"role": "user", "parts": [{"text": str(prompt)}]}
                        ]
                    }

            # Attempt to reconcile model name with server-available models
            try:
                desired = os.getenv("GEMINI_MODEL") or normalized.get("model") or "gemini-2.5-flash"
                # Query models only once per session and cache
                cache_key = "_gemini_models_cache"
                if cache_key not in registry.context:
                    params = dict(registry.context.get("query", {}))
                    base = str(registry.context.get("base_url", "")).rstrip("/")
                    resp = requests.get(f"{base}/v1beta/models", params=params, timeout=15)
                    resp.raise_for_status()
                    data = resp.json()
                    names = [m.get("name", "") for m in data.get("models", [])]
                    # store both resource names and ids
                    ids = [n.split("/", 1)[1] if n.startswith("models/") else n for n in names]
                    registry.context[cache_key] = {"names": names, "ids": ids}
                cache = registry.context.get(cache_key, {})
                ids = cache.get("ids", [])
                # choose best match
                pick = None
                if desired in ids:
                    pick = desired
                else:
                    # prefix match, then contains
                    pick = next((i for i in ids if i.startswith(desired)), None) or next(
                        (i for i in ids if desired.replace("latest", "") in i), None
                    )
                # reasonable default if still none
                if not pick:
                    pick = next((i for i in ids if "2.5" in i and "flash" in i), None) or next(
                        (i for i in ids if "flash" in i), None
                    ) or (ids[0] if ids else desired)
                normalized["model"] = pick
            except Exception:
                # If discovery fails, keep existing normalized model
                pass
        # embedContent mapping
        if url_template.endswith(":embedContent") and method == "POST":
            body = normalized.get("body")
            if not isinstance(body, dict):
                # Accept 'content' (string or dict), 'text', or 'prompt'
                if isinstance(normalized.get("content"), dict):
                    normalized["body"] = {
                        "content": normalized.pop("content"),
                        "taskType": normalized.get("taskType", "SEMANTIC_SIMILARITY"),
                    }
                else:
                    text_val = None
                    if isinstance(normalized.get("content"), str):
                        text_val = normalized.pop("content")
                    else:
                        text_val = normalized.pop("text", None) or normalized.get("prompt")
                    if text_val is not None:
                        normalized["body"] = {
                            "content": {"parts": [{"text": str(text_val)}]},
                            "taskType": normalized.get("taskType", "SEMANTIC_SIMILARITY"),
                        }

        return normalized

    def _run(state: AgentState) -> AgentState:
        if not state.selected_tool:
            state.tool_result = {"error": "No tool selected"}
            return state
        try:
            tool = registry.get(state.selected_tool)
            args = _normalize_args(tool.metadata, state.tool_args or {})
            result = tool.run(args)
            state.tool_result = result
        except Exception as e:
            state.tool_result = {"error": str(e)}
        return state

    return RunnableLambda(_run)


def _respond_node():
    def _run(state: AgentState) -> AgentState:
        # Echo back minimal response; UI can render details
        state.messages.append(
            {
                "role": "assistant",
                "content": f"Tool: {state.selected_tool}\nResult keys: {list((state.tool_result or {}).keys())}",
            }
        )
        return state

    return RunnableLambda(_run)


def build_agent(registry: ToolRegistry):
    graph = StateGraph(AgentState)
    graph.add_node("select_tool", _select_tool_node(registry))
    graph.add_node("execute_tool", _execute_tool_node(registry))
    graph.add_node("respond", _respond_node())

    graph.set_entry_point("select_tool")
    graph.add_edge("select_tool", "execute_tool")
    graph.add_edge("execute_tool", "respond")
    graph.add_edge("respond", END)

    return graph.compile()


def run_agent_once(registry: ToolRegistry, question: str) -> AgentState:
    """Run the agent once and normalize the returned state to AgentState.

    Some LangGraph versions return a plain dict rather than the Pydantic model.
    This function ensures callers always receive an AgentState instance.
    """
    app = build_agent(registry)
    init = AgentState(user_input=question)
    result = app.invoke(init)

    if isinstance(result, AgentState):
        return result

    if isinstance(result, dict):
        try:
            return AgentState(**result)
        except Exception:
            # Last-resort defensive mapping
            return AgentState(
                user_input=str(result.get("user_input", "")),
                selected_tool=result.get("selected_tool"),
                tool_args=result.get("tool_args", {}),
                tool_result=result.get("tool_result"),
                messages=result.get("messages", []),
            )

    raise TypeError(f"Unexpected agent result type: {type(result)}")
