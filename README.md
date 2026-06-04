# 🧠 Smart Tech Digest Generator

An **AI-powered, multi-agent newsletter generator** that researches any tech topic on the web, lets you curate the sources, and produces a polished markdown digest — all orchestrated by a LangGraph state machine with a Human-in-the-Loop approval step.

Available as a **CLI tool**, a **FastAPI REST API** (with Swagger docs), and a **Streamlit web app**.

---

## Problem Statement

Staying up-to-date with rapidly evolving technology is overwhelming. Engineers and researchers waste hours sifting through dozens of articles, blog posts, and papers just to compile a coherent summary for themselves or their team. Existing newsletter tools are either fully manual (you do all the work) or fully automated (no control over quality or source selection).

**There is no middle ground** — a tool that automates the heavy lifting of research while keeping you in control of what makes it into the final output.

## Solution

Smart Tech Digest Generator solves this with a **supervisor-routed, multi-agent pipeline**:

1. **You provide a topic** (e.g., *"Solid state batteries"*).
2. An **AI News Hunter** agent searches the web using Tavily and collects relevant articles.
3. The system **pauses and presents the results** — you pick which articles to keep (via CLI table, Streamlit checkboxes, or API call).
4. An **AI Content Writer** agent synthesizes your approved selection into a professional markdown newsletter.
5. An optional **LLM-as-a-Judge** evaluator scores the output on relevance, completeness, writing quality, and factual grounding.

The entire flow is logged to a trace file for debugging and reproducibility.

---

## Architecture

```mermaid
graph LR
    START --> supervisor
    supervisor -- "news_hunter" --> news_hunter
    news_hunter --> approval["approval (HITL interrupt)"]
    approval --> supervisor
    supervisor -- "content_writer" --> content_writer
    content_writer --> supervisor
    supervisor -- "FINISH" --> END
```

### Nodes

| Node | Role | LLM? |
|---|---|---|
| **Supervisor** | Inspects graph state, decides the next worker via structured output (`RouteDecision`) | ✅ |
| **News Hunter** | Searches the web using Tavily, parses results into structured `Article` objects | ✅ |
| **Approval** | HITL pause point — the runner shows a Rich table and collects user selection | ❌ |
| **Content Writer** | Generates a polished markdown newsletter from approved articles | ✅ |

### Key Design Decisions

- **Supervisor Pattern**: The supervisor is the single routing authority. Every worker returns to it, and it decides `next_step` via `with_structured_output(RouteDecision)`. This makes the graph trivially extensible — add a new worker and update the routing rules.
- **Human-in-the-Loop (HITL)**: Uses LangGraph's `interrupt_before=["approval"]` to pause the graph. The runner captures user input, calls `graph.update_state()`, then resumes with `Command(resume=True)`.
- **State Persistence**: `MemorySaver` checkpoints every state transition, ensuring data integrity across interrupts and resumptions.
- **Deterministic Fallback**: When the user provides their own content via `--content`, a pure Python check in the supervisor bypasses the LLM call entirely and routes straight to `content_writer` — zero latency, zero tokens.

---

## Features

### ✅ Multi-Agent Orchestration
Four specialized nodes wired into a `StateGraph` with conditional edges and loop-back routing.

### ✅ Human-in-the-Loop Curation
The graph pauses after article discovery. You see a formatted table (CLI) or checkboxes (Streamlit) and hand-pick which sources to include.

### ✅ Direct Content Fallback
Skip the web search entirely by providing your own notes in a `.txt` file (CLI), text area, or file upload (Streamlit):
```bash
python main.py "Solid state batteries" --content my_notes.txt
```

### ✅ LLM-as-a-Judge Evaluation
Score the generated digest on 5 dimensions using an LLM evaluator. Optionally use a different model as the judge:
```bash
python main.py "AI agents" --eval
python main.py "AI agents" --eval --judge-model "gemma3:12b"
```

### ✅ Trace Logging
Every node entry/exit, state snapshot, HITL interaction, and evaluation result is logged to `logs/trace_*.txt` for full pipeline observability.

### ✅ FastAPI REST API
Full REST API with interactive Swagger docs at `http://localhost:8000/docs`.

### ✅ Streamlit Web App
Beautiful, interactive frontend with search, curation, generation, and evaluation — all in the browser.

### ✅ Rich CLI Output
Professional terminal output with formatted tables, markdown rendering, and color-coded evaluation scores.

---

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| **Orchestration** | [LangGraph](https://github.com/langchain-ai/langgraph) `>=1.2.2` | State machine with checkpointing, interrupts, conditional edges |
| **LLM** | [Ollama](https://ollama.com/) via `langchain-ollama` `>=1.1.0` | Local/cloud LLM inference, tool calling, structured output |
| **Web Search** | [Tavily](https://tavily.com/) via `langchain-community` | Real-time web search with structured results |
| **Data Validation** | [Pydantic](https://docs.pydantic.dev/) `>=2.13` | Typed models (`Article`, `RouteDecision`, `DigestScore`, `GraphState`) |
| **Configuration** | [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) | `.env` file loading with type validation |
| **REST API** | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) | Auto-generated OpenAPI/Swagger docs, async support |
| **Web UI** | [Streamlit](https://streamlit.io/) | Rapid interactive data app with session state |
| **CLI** | [Rich](https://rich.readthedocs.io/) `>=15.0` | Tables, markdown rendering, colored output |
| **Environment** | [python-dotenv](https://pypi.org/project/python-dotenv/) | `.env` loading |

---

## Project Structure

```
smart_tech_digest_generator/
├── main.py                        # CLI entry point (argparse)
├── api.py                         # FastAPI REST backend
├── streamlit_app.py               # Streamlit web frontend
├── view_graph.py                  # Utility to export graph as PNG
├── pyproject.toml                 # Dependencies (managed by uv)
├── .env                           # API keys (TAVILY_API_KEY, OLLAMA_BASE_URL)
│
├── src/
│   ├── config.py                  # Pydantic Settings (env-based config)
│   ├── models.py                  # Domain models + GraphState TypedDict
│   ├── prompts.py                 # System prompts for all LLM nodes
│   ├── tools.py                   # Tavily search tool factory
│   ├── graph.py                   # StateGraph assembly + compile
│   ├── runner.py                  # Stream/interrupt/resume orchestration (CLI)
│   ├── trace_logger.py            # Node & state trace logging (.txt)
│   ├── evaluator.py               # LLM-as-a-Judge digest scorer
│   └── nodes/
│       ├── supervisor.py          # Router node (structured output)
│       ├── news_hunter.py         # Web search + article parsing
│       ├── approval.py            # HITL passthrough node
│       └── content_writer.py      # Markdown newsletter generator
│
├── output/                        # Generated digests (.md files)
├── logs/                          # Trace logs (.txt files)
└── tests/                         # Test scaffolding (pytest)
```

---

## Setup

### Prerequisites
- Python 3.14+
- [uv](https://docs.astral.sh/uv/) (package manager)
- [Ollama](https://ollama.com/) running locally or access to an Ollama-compatible cloud API
- A [Tavily API key](https://tavily.com/) (free tier available)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd smart_tech_digest_generator

# Install dependencies
uv sync

# Activate the virtual environment
source .venv/bin/activate        # bash/zsh
source .venv/bin/activate.fish   # fish

# Configure environment
cp .env.example .env
# Edit .env with your TAVILY_API_KEY and OLLAMA_BASE_URL
```

### `.env` Configuration

```env
TAVILY_API_KEY=tvly-your-key-here
OLLAMA_BASE_URL=http://localhost:11434   # or your cloud URL
```

If using Ollama locally, pull a model first:
```bash
ollama pull llama3.1
```

---

## Usage

### 🖥️ Option 1: CLI

#### Search Mode (default)
```bash
python main.py "Latest advancements in solid state batteries"
```

#### Direct Content Mode
```bash
python main.py "Solid state batteries" --content my_notes.txt
```

#### With Evaluation
```bash
python main.py "AI agents" --eval
python main.py "AI agents" --eval --judge-model "gemma3:12b"
```

#### Interactive Mode
```bash
python main.py
# Prompts: Topic >
```

---

### 🌐 Option 2: FastAPI + Streamlit (Web App)

Start both services in separate terminals:

**Terminal 1 — FastAPI Backend:**
```bash
uvicorn api:app --reload --port 8000
```

**Terminal 2 — Streamlit Frontend:**
```bash
streamlit run streamlit_app.py --server.port 8501
```

Then open:
- **Streamlit UI**: [http://localhost:8501](http://localhost:8501)
- **Swagger Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## API Reference (Swagger)

The FastAPI backend auto-generates interactive OpenAPI documentation at `/docs`.

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check — returns model & Ollama URL |
| `POST` | `/search` | Search the web for articles on a topic |
| `POST` | `/generate` | Generate a digest from approved articles |
| `POST` | `/generate-direct` | Generate a digest from user-provided text |
| `POST` | `/evaluate` | LLM-as-a-Judge evaluation of a digest |

### Example: Search → Generate flow

**Step 1: Search**
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"topic": "Solid state batteries"}'
```

Response:
```json
{
  "topic": "Solid state batteries",
  "articles": [
    {
      "title": "Toyota's Solid-State Battery Breakthrough",
      "url": "https://example.com/toyota",
      "snippet": "Toyota announced a new prototype...",
      "source": "Web Search"
    }
  ],
  "count": 8
}
```

**Step 2: Generate**
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "Solid state batteries",
    "approved_articles": [
      {
        "title": "Toyota Breakthrough",
        "url": "https://example.com/toyota",
        "snippet": "Toyota announced a new prototype...",
        "source": "Web Search"
      }
    ]
  }'
```

Response:
```json
{
  "topic": "Solid state batteries",
  "digest_markdown": "# Smart Tech Digest: Solid state batteries\n...",
  "generated_at": "2026-06-04T22:22:22",
  "output_file": "output/solid_state_batteries_digest.md"
}
```

**Step 3: Evaluate (optional)**
```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "topic": "Solid state batteries",
    "approved_articles": [...],
    "digest_markdown": "# Smart Tech Digest...",
    "judge_model": "gemma3:12b"
  }'
```

Response:
```json
{
  "judge_model": "gemma3:12b",
  "relevance": 9,
  "completeness": 8,
  "writing_quality": 8,
  "factual_grounding": 7,
  "overall": 8,
  "feedback": "The digest covers all approved articles well..."
}
```

---

## Trace Logging

Every run generates a trace file in `logs/`:

```
================================================================================
  SMART TECH DIGEST — TRACE LOG
  Topic    : Solid state batteries
  Started  : 2026-06-04T22:17:26
================================================================================

[22:17:26.123] ● EVENT  GRAPH_START
           Thread: a1b2c3 | Model: ministral-3:8b

[22:17:27.456] ▶ ENTER  node: supervisor
             State snapshot:
               topic: "Solid state batteries"
               raw_articles: []
               approved_articles: []

[22:17:28.789] ◀ EXIT   node: supervisor
           ↳ next_step: "news_hunter"

[22:17:35.012] ● EVENT  HITL_INTERRUPT
           Graph paused at approval node

[22:17:42.345] ● EVENT  HITL_SELECTION
           User approved 3 of 8 articles

────────────────────────────────────────────────────────────────────────────────
[22:17:55.678] ★ EVALUATION (LLM-as-a-Judge)
────────────────────────────────────────────────────────────────────────────────
  judge_model: gemma3:12b
  relevance: 9
  completeness: 8
  writing_quality: 8
  factual_grounding: 7
  overall: 8
  feedback: The digest covers all approved articles well...
────────────────────────────────────────────────────────────────────────────────
```

---

## LLM-as-a-Judge Evaluation

The evaluation system uses the supervisor's LLM (or an alternate model specified via `--judge-model`) to score the final digest on:

| Criterion | What It Measures |
|---|---|
| **Relevance** | Does the digest stay focused on the requested topic? |
| **Completeness** | Does it cover all the approved articles? |
| **Writing Quality** | Structure, clarity, grammar, professional tone |
| **Factual Grounding** | Does it faithfully represent sources vs. hallucinate? |
| **Overall** | Holistic quality rating |

Scores are displayed as a Rich table (CLI), color-coded score cards (Streamlit), or JSON (API).

### Multi-Model Evaluation

You can use a stronger model as the judge to evaluate a faster model's output:

```bash
# CLI
python main.py "Quantum computing" --eval --judge-model "gemma3:27b"

# API
curl -X POST http://localhost:8000/evaluate \
  -d '{"topic": "...", "digest_markdown": "...", "approved_articles": [...], "judge_model": "gemma3:27b"}'
```

---

## CLI Reference

```
usage: main.py [-h] [--content CONTENT] [--eval] [--judge-model JUDGE_MODEL] [topic]

Smart Tech Digest Generator

positional arguments:
  topic                 Research topic

options:
  -h, --help            show this help message and exit
  --content CONTENT     Path to a .txt file with user-provided content
  --eval                Enable LLM-as-a-Judge evaluation of the digest
  --judge-model MODEL   Model to use as the judge (default: same as pipeline)
```

---

## License

MIT
