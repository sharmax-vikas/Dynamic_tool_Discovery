import os
from typing import Any, Dict

import streamlit as st
from dotenv import load_dotenv

from dynamic_tool_discovery import (
    ToolRegistry,
    parse_openapi_spec,
    build_tools_from_openapi,
    get_llm,
    generate_tool_description,
    infer_capabilities,
    run_agent_once,
)

load_dotenv(override=False)

st.set_page_config(page_title="Dynamic Tool Discovery", layout="wide")

if "registry" not in st.session_state:
    st.session_state.registry = ToolRegistry()

registry: ToolRegistry = st.session_state.registry

with st.sidebar:
    st.header("API Context")
    default_base = os.getenv("DEFAULT_API_BASE_URL", "")
    base_url = st.text_input("Base URL (optional)", value=default_base, placeholder="https://api.example.com")

    st.subheader("Auth Header (optional)")
    default_auth = os.getenv("DEFAULT_AUTH_HEADER", "")
    auth_value = st.text_input("Authorization", value=default_auth, placeholder="Bearer <token>")

    if base_url:
        registry.context["base_url"] = base_url
    if auth_value:
        registry.context.setdefault("headers", {})["Authorization"] = auth_value

    # Common for Gemini API (supports API key via query param ?key=...) or for other APIs that accept query keys
    st.subheader("API Key (query param)")
    api_key_query = st.text_input("Query param 'key' (optional)", value=os.getenv("GOOGLE_API_KEY", ""), placeholder="<api_key>")
    if api_key_query:
        registry.context.setdefault("query", {})["key"] = api_key_query

    st.divider()
    model = st.text_input("Gemini model", value=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    if model:
        os.environ["GEMINI_MODEL"] = model

st.title("🔧 Dynamic Tool Discovery")

with st.expander("1) Upload/OpenAPI and Register Tools", expanded=True):
    uploaded = st.file_uploader("OpenAPI file (YAML/JSON)", type=["yaml", "yml", "json"])  # type: ignore
    raw_text = st.text_area("...or paste OpenAPI JSON/YAML", height=200)

    if st.button("Parse & Register Tools", type="primary"):
        try:
            if uploaded is not None:
                content = uploaded.read().decode("utf-8")
            elif raw_text.strip():
                content = raw_text
            else:
                st.warning("Provide an OpenAPI spec via upload or paste.")
                st.stop()

            spec = parse_openapi_spec(content)
            tool_names = build_tools_from_openapi(spec, registry, base_url=base_url or None)

            # Enrich descriptions + capabilities
            llm = get_llm(temperature=0)
            for name in tool_names:
                tool = registry.get(name)
                # Look up the original operation context for better descriptions (best-effort)
                op = None
                try:
                    path = tool.metadata.get("url_template")
                    method = tool.metadata.get("method").lower()
                    op = spec.get("paths", {}).get(path, {}).get(method, {})
                except Exception:
                    op = None

                try:
                    context: Dict[str, Any] = {
                        "name": name,
                        "method": tool.metadata.get("method"),
                        "path": tool.metadata.get("url_template"),
                        "summary": (op or {}).get("summary"),
                        "params": (op or {}).get("parameters"),
                    }
                    desc = generate_tool_description(llm, context)
                    tool.description = desc.strip()
                except Exception:
                    # Keep initial description
                    pass

                try:
                    caps = infer_capabilities(tool.metadata, op)
                    tool.metadata.update(caps)
                except Exception:
                    pass

            st.success(f"Registered {len(tool_names)} tools.")
        except Exception as e:
            st.error(f"Failed to parse/register tools: {e}")

with st.expander("2) Registered Tools", expanded=False):
    tools = registry.list()
    if not tools:
        st.info("No tools registered yet.")
    else:
        for name, tool in tools.items():
            with st.container(border=True):
                st.markdown(f"**{name}** — {tool.description}")
                meta = tool.metadata.copy()
                st.caption(str(meta))

st.divider()

st.subheader("3) Ask the Agent")
question = st.text_input("What do you want to do?")
if st.button("Run", type="primary"):
    if not registry.list():
        st.warning("Register tools first.")
        st.stop()
    if not question.strip():
        st.warning("Ask a question.")
        st.stop()

    # Validate Base URL presence if tools use path-based endpoints
    needs_base = any(
        str(t.metadata.get("url_template", "")).startswith("/") for t in registry.list().values()
    )
    if needs_base and not registry.context.get("base_url"):
        st.warning(
            "Base URL is required for path-based endpoints (e.g., https://generativelanguage.googleapis.com). Set it in the sidebar and try again."
        )
        st.stop()

    with st.spinner("Thinking and executing..."):
        final_state = run_agent_once(registry, question)

    st.success("Done")
    st.write({
        "selected_tool": final_state.selected_tool,
        "tool_args": final_state.tool_args,
    })

    if final_state.tool_result is not None:
        st.json(final_state.tool_result)
