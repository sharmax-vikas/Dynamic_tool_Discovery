from __future__ import annotations

import os
from typing import Any, Dict

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv(override=False)


def _resolve_model_name() -> str:
    # Default per user request; fallback chain
    return os.getenv("GEMINI_MODEL") or "gemini-2.5-flash"


def get_llm(**kwargs: Any) -> ChatGoogleGenerativeAI:
    """Return a configured Gemini chat model via LangChain.

    Respects env:
    - GOOGLE_API_KEY or GEMINI_API_KEY (at least one required)
    - GEMINI_MODEL (optional; default gemini-2.5-flash)
    """
    model = _resolve_model_name()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API key. Set GOOGLE_API_KEY or GEMINI_API_KEY in your .env or environment."
        )

    # Ensure downstream library sees GOOGLE_API_KEY, and also pass explicitly to avoid ADC.
    os.environ.setdefault("GOOGLE_API_KEY", api_key)

    llm = ChatGoogleGenerativeAI(model=model, google_api_key=api_key, **kwargs)
    return llm


def generate_tool_description(llm: ChatGoogleGenerativeAI, context: Dict[str, Any]) -> str:
    """Use the LLM to generate a concise, helpful tool description from context.

    Context may include: name, method, path, summary, parameters, request example, response example.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert API tooling assistant. Given an API operation context, write a concise one-line description for a tool that calls it. Use verbs, avoid jargon, mention key inputs, and outcomes. 20-30 words max.",
            ),
            (
                "human",
                "Context JSON:\n{context}\n\nReturn only the description line.",
            ),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context})
