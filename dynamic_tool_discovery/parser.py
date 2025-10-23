from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import yaml
from pydantic import BaseModel, create_model

from .registry import ToolRegistry


def parse_openapi_spec(raw: str) -> Dict[str, Any]:
    """Parse an OpenAPI spec from YAML or JSON string into a Python dict."""
    raw = raw.strip()
    try:
        if raw.startswith("{"):
            return json.loads(raw)
        return yaml.safe_load(raw)
    except Exception as e:
        raise ValueError(f"Failed to parse OpenAPI spec: {e}") from e


def _build_input_model_from_operation(op: Dict[str, Any], name: str) -> type[BaseModel]:
    """Construct a Pydantic model for an operation's inputs.

    Heuristics:
    - Path & query params go under an object field `query` (dict)
    - Request body (JSON) goes under `body`
    - Path params are interpolated in the URL template; also included in `query` for simplicity
    """
    fields: Dict[str, Tuple[Any, Any]] = {}

    # Collect query/path params into a single dict field
    params_schema: Dict[str, Any] = {}
    for param in op.get("parameters", []) or []:
        pname = param.get("name", "param")
        required = bool(param.get("required"))
        schema = (param.get("schema") or {}).copy()
        py_type: Any = str
        t = schema.get("type")
        if t == "integer":
            py_type = int
        elif t == "number":
            py_type = float
        elif t == "boolean":
            py_type = bool
        else:
            py_type = str
        # Optional fields default to None
        params_schema[pname] = (Optional[py_type], None) if not required else (py_type, ...)

    if params_schema:
        QueryModel = create_model(f"{name}Query", **params_schema)  # type: ignore
        fields["query"] = (Optional[QueryModel], None)

    # Request body
    body_schema = (
        (op.get("requestBody") or {}).get("content", {}).get("application/json", {}).get("schema")
    )
    if body_schema:
        # Loosely typed, allow dict
        fields["body"] = (Optional[dict], None)

    if not fields:
        # Tool with no inputs
        fields = {"noop": (Optional[str], None)}

    return create_model(f"{name}Input", **fields)  # type: ignore


def build_tools_from_openapi(
    spec: Dict[str, Any],
    registry: ToolRegistry,
    *,
    base_url: Optional[str] = None,
) -> List[str]:
    """From an OpenAPI spec dict, register tools into the registry and return tool names.

    Args:
        spec: Parsed OpenAPI dict
        registry: ToolRegistry to populate
        base_url: Optional base URL to set into registry.context
    """
    # Prefer explicit base_url argument; else try to pick from spec.servers[0].url
    if base_url:
        registry.context["base_url"] = base_url
    else:
        try:
            servers = spec.get("servers") or []
            if servers and isinstance(servers, list):
                first = servers[0] or {}
                url = first.get("url")
                if isinstance(url, str) and url.strip():
                    registry.context["base_url"] = url.rstrip("/")
        except Exception:
            pass

    tool_names: List[str] = []
    paths = spec.get("paths", {})

    for path, methods in paths.items():
        for method, op in (methods or {}).items():
            if method.lower() not in {"get", "post", "put", "patch", "delete"}:
                continue
            op_id = op.get("operationId") or f"{method}_{path.strip('/').replace('/', '_')}"
            safe_name = op_id.replace(" ", "_")

            # Build input model
            InModel = _build_input_model_from_operation(op, safe_name)

            # Initial description from summary/description
            desc = op.get("summary") or op.get("description") or f"Call {method.upper()} {path}"

            # Register the HTTP endpoint tool
            registry.register_http_endpoint(
                name=safe_name,
                method=method,
                url_template=path,
                description=desc,
                input_model=InModel,
            )
            tool_names.append(safe_name)

    return tool_names
