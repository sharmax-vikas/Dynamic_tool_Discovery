from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel, ValidationError
import requests


@dataclass
class Tool:
    """Represents a callable tool with structured inputs.

    Attributes:
        name: Unique tool name.
        description: Human-readable description of what the tool does.
        input_model: Optional Pydantic model class describing inputs.
        runner: Callable that executes the tool given validated inputs.
        metadata: Arbitrary metadata (e.g., method, url, categories, auth_required).
    """

    name: str
    description: str
    input_model: Optional[type[BaseModel]]
    runner: Callable[[Dict[str, Any]], Any]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def run(self, inputs: Dict[str, Any]) -> Any:
        if self.input_model is not None:
            try:
                validated = self.input_model(**inputs)
                payload = validated.model_dump()
            except ValidationError as e:
                raise ValueError(f"Invalid inputs for tool '{self.name}': {e}") from e
        else:
            payload = inputs
        return self.runner(payload)


class ToolRegistry:
    """Registry for tools that supports runtime registration and invocation."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        # Default execution context (e.g., base_url, headers) can be set from UI
        self.context: Dict[str, Any] = {}

    # Runtime tool registration
    def register(self, tool: Tool, overwrite: bool = False) -> None:
        if not overwrite and tool.name in self._tools:
            raise KeyError(f"Tool '{tool.name}' already exists; set overwrite=True to replace.")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not found")
        return self._tools[name]

    def list(self) -> Dict[str, Tool]:
        return dict(self._tools)

    # Invocation
    def call(self, name: str, inputs: Dict[str, Any]) -> Any:
        tool = self.get(name)
        return tool.run(inputs)

    # Convenience for simple HTTP endpoint tools
    def register_http_endpoint(
        self,
        *,
        name: str,
        method: str,
        url_template: str,
        description: str,
        input_model: Optional[type[BaseModel]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        method = method.upper()
        hdrs = headers.copy() if headers else {}

        def _runner(inputs: Dict[str, Any]) -> Any:
            # Merge context headers (e.g., auth) with provided headers.
            ctx_headers = dict(self.context.get("headers", {}))
            req_headers = {**ctx_headers, **hdrs}

            base_url = self.context.get("base_url", "")

            # Split inputs into params/body heuristically
            query = inputs.get("query") if isinstance(inputs.get("query"), dict) else None
            body = inputs.get("body") if isinstance(inputs.get("body"), (dict, list)) else None

            # Build URL from template with path params if present. Accept params both at top-level and inside `query`.
            import re

            path_param_names = set(re.findall(r"\{([^}]+)\}", url_template))
            substitution_values: Dict[str, Any] = {}
            for name in path_param_names:
                if name in inputs:
                    substitution_values[name] = inputs[name]
                elif query and name in query:
                    substitution_values[name] = query[name]

            # Safe replacement without KeyError if some params missing
            url = url_template
            for name, value in substitution_values.items():
                url = url.replace("{" + name + "}", str(value))

            if url.startswith("/"):
                if base_url:
                    url = base_url.rstrip("/") + url
                else:
                    raise ValueError(
                        "Base URL is not set. Set it in the sidebar (e.g., https://generativelanguage.googleapis.com) before calling path-based endpoints."
                    )

            # Avoid duplicating path params in query string
            if query and path_param_names:
                query = {k: v for k, v in query.items() if k not in path_param_names}

            # Merge default query params from context (e.g., API keys like ?key=...)
            ctx_query = dict(self.context.get("query", {}))
            merged_query = {**ctx_query, **(query or {})} if (ctx_query or query) else None

            resp = requests.request(
                method,
                url,
                headers=req_headers,
                params=merged_query,
                json=body,
                timeout=30,
            )
            try:
                return {
                    "status": resp.status_code,
                    "headers": dict(resp.headers),
                    "json": resp.json(),
                    "text": resp.text,
                    "url": resp.url,
                }
            except ValueError:
                # Not JSON
                return {
                    "status": resp.status_code,
                    "headers": dict(resp.headers),
                    "text": resp.text,
                    "url": resp.url,
                }

        self.register(
            Tool(
                name=name,
                description=description,
                input_model=input_model,
                runner=_runner,
                metadata={
                    "type": "http",
                    "method": method,
                    "url_template": url_template,
                    "headers": hdrs,
                },
            )
        )
