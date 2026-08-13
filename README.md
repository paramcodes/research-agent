# Research Agent

A Streamlit research assistant that plans parallel web, arXiv, and math-tool
queries, critiques evidence coverage, retries focused gaps once, and returns a
source-grounded Markdown answer.

## Run locally

1. Create and activate a Python virtual environment.
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add
   `GEMINI_API_KEY` and `TAVILY_API_KEY`.
4. Start the app: `streamlit run app.py`.

The math adapter calls the hosted Math MCP server at
`https://math-mcp.fastmcp.app/mcp`; it requires no local math-server install.
Set `GEMINI_MODEL` to override the default `gemini-3.6-flash` model.

## Test

Run `python -m pytest -q`.

## Deployment

Deploy the repository with Streamlit Community Cloud and place
`GEMINI_API_KEY` and `TAVILY_API_KEY` in its secrets settings. Do not commit
the local `secrets.toml` file.
