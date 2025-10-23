"""Dynamic Tool Discovery package.

Provides:
- Tool and ToolRegistry for runtime tool registration
- OpenAPI parser to auto-generate tools from specs
- LLM-powered description generation and capability inference
- A minimal LangGraph agent that selects and executes tools
"""

from .registry import Tool, ToolRegistry
from .parser import parse_openapi_spec, build_tools_from_openapi
from .llm import get_llm, generate_tool_description
from .infer import infer_capabilities
from .agent import build_agent, run_agent_once

__all__ = [
    "Tool",
    "ToolRegistry",
    "parse_openapi_spec",
    "build_tools_from_openapi",
    "get_llm",
    "generate_tool_description",
    "infer_capabilities",
    "build_agent",
    "run_agent_once",
]
