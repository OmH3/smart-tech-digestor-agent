from pydantic import BaseModel, Field, HttpUrl
from datetime import datetime

from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
import operator

class Article(BaseModel):
    title: str
    url: str
    snippet: str
    source: str = "Unknown"

class ApprovedArticles(BaseModel):
    """Wraps the human's selection after review."""
    selected_indices: list[int] = Field(
        description="0-based indices of articles the user approved"
    )

class DigestOutput(BaseModel):
    title: str
    generated_at: datetime
    topic: str
    markdown_content: str          # The final newsletter
    article_count: int

class RouteDecision(BaseModel):
    """Structured output the supervisor LLM returns."""
    next_worker: str = Field(
        description="One of: 'news_hunter', 'content_writer', 'FINISH'"
    )
    reasoning: str = ""


class GraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]    # chat history
    topic: str                                              # user's request
    user_content: list[dict]                                # user-provided content (bypass search)
    raw_articles: Annotated[list[dict], operator.add]       # from News Hunter
    approved_articles: list[dict]                           # after human review
    digest_markdown: str                                    # final output
    next_step: str                                          # routing decision
