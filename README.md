# Dynamic Tool Discovery

An AI agent that performs dynamic tool discovery from API documentation, using Gemini (gemini-2.5-flash) with LangChain and LangGraph. Includes a Streamlit UI to upload OpenAPI specs, register tools at runtime, and query the agent.

## Features

- Runtime tool registration
- API documentation parsing (OpenAPI YAML/JSON)
- Automatic tool description generation (LLM)
- Tool capability inference (heuristics)
- LangGraph agent to select and execute tools
- Streamlit UI for interactive testing

## Setup (Windows, PowerShell)

1) Create and activate a uv virtual environment (already configured by this repo):

```powershell
uv venv
```

1) Install dependencies (uv manages `pyproject.toml`):

```powershell
uv sync
```

1) Environment variables: copy `.env.example` to `.env` and fill in values.

```powershell
Copy-Item .env.example .env
# Then edit .env and set GOOGLE_API_KEY (preferred) or GEMINI_API_KEY
```

## Run the Streamlit UI

```powershell
uv run streamlit run app.py
```

Then open the local URL shown in the terminal.

## Configure Gemini (Google Generative Language REST)

In the Streamlit sidebar, fill in:

- Base URL: `https://generativelanguage.googleapis.com`
- Query param 'key': your Google API key (the app appends `?key=...` to requests)
- Authorization: leave blank when using the key query param
- Gemini model: `gemini-2.5-flash` (you can change it; the agent will also reconcile to valid IDs)

You can also set `GOOGLE_API_KEY` or `GEMINI_API_KEY` in `.env` — the app will pick it up.

### Example OpenAPI (paste into the UI)

Paste this YAML into the "Paste OpenAPI JSON/YAML" box and click "Parse & Register Tools":

```yaml
openapi: 3.0.3
info:
  title: Google Generative Language (Gemini)
  version: v1beta
servers:
  - url: https://generativelanguage.googleapis.com
paths:
  /v1beta/models:
    get:
      operationId: listModels
      summary: List available Gemini models
      parameters:
        - name: pageSize
          in: query
          required: false
          schema: { type: integer }
        - name: pageToken
          in: query
          required: false
          schema: { type: string }
      responses: { "200": { description: OK } }
  /v1beta/models/{model}:generateContent:
    post:
      operationId: generateContent
      summary: Generate content with a model
      parameters:
        - name: model
          in: path
          required: true
          schema: { type: string, example: gemini-2.5-flash }
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              properties:
                contents:
                  type: array
                  items: { type: object }
                generationConfig: { type: object }
                safetySettings:
                  type: array
                  items: { type: object }
      responses: { "200": { description: OK } }
  /v1beta/models/{model}:embedContent:
    post:
      operationId: embedContent
      summary: Create embeddings with a model
      parameters:
        - name: model
          in: path
          required: true
          schema: { type: string, example: text-embedding-004 }
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              properties:
                content: { type: object }
                taskType:
                  type: string
                  enum:
                    - RETRIEVAL_DOCUMENT
                    - RETRIEVAL_QUERY
                    - SEMANTIC_SIMILARITY
                    - CLASSIFICATION
                    - CLUSTERING
                    - QUESTION_ANSWERING
                    - FACT_VERIFICATION
      responses: { "200": { description: OK } }
```

## Usage

1. In the sidebar, set Base URL and Query param 'key' (Authorization is optional).
2. Upload or paste an OpenAPI spec (e.g., the Gemini YAML above); click "Parse & Register Tools".
3. Ask the agent to perform an action (e.g., "List Gemini models", "Generate a haiku about sunrise", "Embed the sentence: machine learning is fun").
4. The agent selects a tool, shapes inputs (e.g., wraps prompts for `generateContent`, picks embedding model for `embedContent`), executes, and shows the result.

## Gemini specifics handled for you

- Model normalization:
  - Text generation defaults to `gemini-2.5-flash` (can be overridden in the sidebar).
  - Embeddings default to `text-embedding-004` (supports `embedding-001` too).
  - The agent normalizes `{model}` path param to a valid model ID based on your settings and available models.
- Request shaping:
  - `generateContent` — converts simple `prompt`/`text` into `{ contents: [{ role: "user", parts: [{ text }] }] }`.
  - `embedContent` — accepts `content` (string or object), or `text`/`prompt`, and builds `{ content: { parts: [{ text }] }, taskType: "SEMANTIC_SIMILARITY" }`.
- API key handling: add your key in the sidebar field; the app appends `?key=YOUR_KEY` to requests.

## Troubleshooting

- "Base URL is not set" — add `https://generativelanguage.googleapis.com` in the sidebar, or include a `servers:` block in your OpenAPI spec.
- "unexpected model name format" — the agent now reconciles to valid model IDs; ensure the sidebar model is a known one (e.g., `gemini-2.5-flash`, `gemini-2.0-pro`).
- "contents is not specified" — the agent wraps your prompt automatically; if you pass a custom body, ensure it includes `contents` for generation, or `content` for embeddings.

## Notes

- Default model is `gemini-2.5-flash` (override with `GEMINI_MODEL`).
- Set GOOGLE_API_KEY (preferred) or GEMINI_API_KEY. The app maps GEMINI_API_KEY to GOOGLE_API_KEY internally to avoid GCP ADC fallback.
- The OpenAPI parser is lightweight and may not support all advanced features; contributions welcome.
- Ensure your API allows cross-origin requests if you proxy via the browser; Streamlit runs server-side, so most APIs will work with proper auth.

