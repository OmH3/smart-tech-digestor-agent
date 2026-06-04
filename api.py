"""
FastAPI backend for the Smart Tech Digest Generator.

Exposes REST endpoints that mirror the CLI pipeline:
  1. Search for articles on a topic
  2. Generate a digest from approved (or user-provided) articles
  3. Evaluate a generated digest with LLM-as-a-Judge

Swagger docs available at: http://localhost:8000/docs
"""

import os
import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Path setup ──────────────────────────────────────────────────────────────
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from config import Settings
from evaluator import evaluate_digest
from models import Article
from nodes.content_writer import content_writer_node
from nodes.news_hunter import news_hunter_node
from prompts import CONTENT_WRITER_SYSTEM_PROMPT
from tools import get_search_tool
from trace_logger import TraceLogger


# ── Lifespan (load settings once) ──────────────────────────────────────────
settings: Settings | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global settings
    load_dotenv()
    settings = Settings()
    yield


# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Smart Tech Digest Generator API",
    description=(
        "AI-powered, multi-agent newsletter generator. "
        "Search the web for tech articles, curate your sources, "
        "and generate a polished markdown digest — backed by LangGraph + Ollama."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════════
# Request / Response Schemas
# ═══════════════════════════════════════════════════════════════════════════

class SearchRequest(BaseModel):
    """Request body for the /search endpoint."""
    topic: str = Field(..., description="The tech topic to search for", examples=["Solid state batteries"])


class ArticleResponse(BaseModel):
    """A single article returned from the search."""
    title: str
    url: str
    snippet: str
    source: str = "Unknown"


class SearchResponse(BaseModel):
    """Response from the /search endpoint."""
    topic: str
    articles: list[ArticleResponse]
    count: int


class GenerateRequest(BaseModel):
    """Request body for the /generate endpoint."""
    topic: str = Field(..., description="Research topic for the digest")
    approved_articles: list[ArticleResponse] = Field(
        ..., description="List of approved articles to include in the digest"
    )


class GenerateDirectRequest(BaseModel):
    """Request body for the /generate-direct endpoint (user-provided content)."""
    topic: str = Field(..., description="Research topic for the digest")
    content: str = Field(..., description="Raw text content provided by the user")


class DigestResponse(BaseModel):
    """Response containing the generated digest."""
    topic: str
    digest_markdown: str
    generated_at: str
    output_file: str


class EvalRequest(BaseModel):
    """Request body for the /evaluate endpoint."""
    topic: str
    approved_articles: list[ArticleResponse]
    digest_markdown: str
    judge_model: str | None = Field(
        default=None,
        description="Optional: model to use as the judge (defaults to pipeline model)",
    )


class EvalResponse(BaseModel):
    """Response from the /evaluate endpoint."""
    judge_model: str
    relevance: int
    completeness: int
    writing_quality: int
    factual_grounding: int
    overall: int
    feedback: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model: str
    ollama_url: str


# ═══════════════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/", tags=["Health"])
async def root():
    """Root endpoint — redirects to docs."""
    return {"message": "Smart Tech Digest Generator API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check if the API and its dependencies are healthy."""
    return HealthResponse(
        status="ok",
        model=settings.llm_model,
        ollama_url=settings.ollama_base_url,
    )


@app.post("/search", response_model=SearchResponse, tags=["Pipeline"])
async def search_articles(request: SearchRequest):
    """
    **Step 1 — Search the web for articles on a given topic.**

    Uses Tavily to find relevant tech articles. Returns a list of articles
    with title, URL, snippet, and source. The user can then select which
    articles to approve before generating the digest.
    """
    tracer = TraceLogger(request.topic)
    tracer.log_event("API_SEARCH", f"Topic: {request.topic}")

    try:
        search_tool = get_search_tool(settings)
        tool_output = search_tool.invoke({"query": request.topic})

        articles = []
        if isinstance(tool_output, list):
            for item in tool_output:
                url = item.get("url", "")
                if not url or not (url.startswith("http://") or url.startswith("https://")):
                    url = "https://example.com/missing-url"
                try:
                    article = ArticleResponse(
                        title=item.get("title", "Untitled"),
                        url=url,
                        snippet=item.get("content", item.get("snippet", "")),
                        source=item.get("source", "Web Search"),
                    )
                    articles.append(article)
                except Exception:
                    continue

        tracer.log_event("SEARCH_COMPLETE", f"Found {len(articles)} articles")

        return SearchResponse(
            topic=request.topic,
            articles=articles,
            count=len(articles),
        )
    except Exception as e:
        tracer.log_event("SEARCH_ERROR", str(e))
        raise HTTPException(status_code=500, detail=f"Search failed: {e}")


@app.post("/generate", response_model=DigestResponse, tags=["Pipeline"])
async def generate_digest(request: GenerateRequest):
    """
    **Step 2 — Generate a markdown digest from approved articles.**

    Takes the user's curated selection of articles (from the /search step)
    and generates a polished newsletter using the Content Writer LLM agent.
    The output is saved to the `output/` directory.
    """
    tracer = TraceLogger(request.topic)
    tracer.log_event("API_GENERATE", f"Topic: {request.topic} | Articles: {len(request.approved_articles)}")

    try:
        articles_as_dicts = [art.model_dump() for art in request.approved_articles]

        # Build a minimal state for the content_writer_node
        from langchain_core.messages import HumanMessage

        state = {
            "topic": request.topic,
            "messages": [HumanMessage(content=f"Research topic: {request.topic}")],
            "user_content": [],
            "raw_articles": [],
            "approved_articles": articles_as_dicts,
            "digest_markdown": "",
            "next_step": "",
        }
        config = {"configurable": {"settings": settings}}

        result = content_writer_node(state, config)
        digest_markdown = result.get("digest_markdown", "")

        # Save to file
        os.makedirs("output", exist_ok=True)
        filename = f"output/{request.topic.lower().replace(' ', '_')}_digest.md"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(digest_markdown)

        tracer.log_event("GENERATE_COMPLETE", f"Saved: {filename}")

        return DigestResponse(
            topic=request.topic,
            digest_markdown=digest_markdown,
            generated_at=datetime.now().isoformat(),
            output_file=filename,
        )
    except Exception as e:
        tracer.log_event("GENERATE_ERROR", str(e))
        raise HTTPException(status_code=500, detail=f"Generation failed: {e}")


@app.post("/generate-direct", response_model=DigestResponse, tags=["Pipeline"])
async def generate_direct(request: GenerateDirectRequest):
    """
    **Direct Content Mode — Skip search, use your own text.**

    Provide raw text content (notes, summaries, bullet points) and the
    system generates a digest directly without searching the web.
    """
    tracer = TraceLogger(request.topic)
    tracer.log_event("API_GENERATE_DIRECT", f"Topic: {request.topic}")

    try:
        user_articles = [{
            "title": f"User Notes: {request.topic}",
            "url": "user-provided",
            "snippet": request.content,
            "source": "user-upload",
        }]

        from langchain_core.messages import HumanMessage

        state = {
            "topic": request.topic,
            "messages": [HumanMessage(content=f"Research topic: {request.topic}")],
            "user_content": user_articles,
            "raw_articles": [],
            "approved_articles": user_articles,
            "digest_markdown": "",
            "next_step": "",
        }
        config = {"configurable": {"settings": settings}}

        result = content_writer_node(state, config)
        digest_markdown = result.get("digest_markdown", "")

        os.makedirs("output", exist_ok=True)
        filename = f"output/{request.topic.lower().replace(' ', '_')}_digest.md"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(digest_markdown)

        tracer.log_event("GENERATE_DIRECT_COMPLETE", f"Saved: {filename}")

        return DigestResponse(
            topic=request.topic,
            digest_markdown=digest_markdown,
            generated_at=datetime.now().isoformat(),
            output_file=filename,
        )
    except Exception as e:
        tracer.log_event("GENERATE_DIRECT_ERROR", str(e))
        raise HTTPException(status_code=500, detail=f"Direct generation failed: {e}")


@app.post("/evaluate", response_model=EvalResponse, tags=["Evaluation"])
async def evaluate(request: EvalRequest):
    """
    **LLM-as-a-Judge — Evaluate the quality of a generated digest.**

    Scores the digest on 5 dimensions (1-10 each):
    - **Relevance**: Focus on the requested topic
    - **Completeness**: Coverage of all approved articles
    - **Writing Quality**: Structure, clarity, grammar
    - **Factual Grounding**: Faithfulness to source material
    - **Overall**: Holistic quality rating

    Optionally specify a different `judge_model` for cross-model evaluation.
    """
    tracer = TraceLogger(request.topic)
    tracer.log_event("API_EVALUATE", f"Judge: {request.judge_model or settings.llm_model}")

    try:
        articles_as_dicts = [art.model_dump() for art in request.approved_articles]

        eval_result = evaluate_digest(
            topic=request.topic,
            approved_articles=articles_as_dicts,
            digest_markdown=request.digest_markdown,
            settings=settings,
            judge_model=request.judge_model,
        )

        tracer.log_eval(eval_result)

        return EvalResponse(**eval_result)
    except Exception as e:
        tracer.log_event("EVALUATE_ERROR", str(e))
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {e}")
