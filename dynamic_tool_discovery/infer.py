from __future__ import annotations

from typing import Any, Dict, List


def infer_capabilities(metadata: Dict[str, Any], op: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Heuristically infer capabilities/categories from HTTP metadata and operation spec.

    Returns keys:
    - category: read | write | delete | search | update
    - requires_auth: bool
    - tags: List[str]
    """
    method = (metadata.get("method") or "get").lower()
    path = (metadata.get("url_template") or "").lower()

    category = "read"
    if method == "get":
        if any(k in path for k in ["search", "query", "find"]):
            category = "search"
        else:
            category = "read"
    elif method in {"post"}:
        category = "write"
    elif method in {"put", "patch"}:
        category = "update"
    elif method in {"delete"}:
        category = "delete"

    requires_auth = False
    # Heuristic: if security defined in op or path mentions apiKey/bearer
    if op:
        security = op.get("security") or []
        requires_auth = bool(security)
    if any(k in path for k in ["/admin", "/me", "/user", "/account"]):
        requires_auth = True

    tags: List[str] = []
    if op and op.get("tags"):
        tags.extend(op.get("tags"))
    if "search" in category:
        tags.append("search")
    if requires_auth:
        tags.append("auth")

    return {"category": category, "requires_auth": requires_auth, "tags": sorted(set(tags))}
