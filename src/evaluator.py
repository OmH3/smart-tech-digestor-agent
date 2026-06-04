"""
Evaluator — LLM-as-a-Judge that scores the generated digest.

Uses the supervisor's LLM (or an alternate model) to evaluate the final
digest on multiple dimensions: relevance, completeness, writing quality,
and factual grounding.
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from config import Settings


class DigestScore(BaseModel):
    """Structured evaluation output from the LLM judge."""
    relevance: int = Field(description="1-10: How relevant is the digest to the topic?")
    completeness: int = Field(description="1-10: Does it cover the key articles adequately?")
    writing_quality: int = Field(description="1-10: Clarity, structure, grammar, tone")
    factual_grounding: int = Field(description="1-10: Does it stick to the source material vs hallucinate?")
    overall: int = Field(description="1-10: Overall quality score")
    feedback: str = Field(description="2-3 sentence constructive feedback for improvement", default="")


EVAL_SYSTEM_PROMPT = """\
You are an expert technical editor acting as a judge.

You will be given:
1. The original **topic** the user requested.
2. The **source articles** (titles and snippets) that were approved.
3. The **generated newsletter digest**.

Evaluate the digest and return a JSON matching the schema exactly.

### Scoring Criteria (1-10 each)
- **relevance**: Does the digest stay focused on the requested topic?
- **completeness**: Does it cover all the approved articles? Are any missing?
- **writing_quality**: Is it well-structured, clear, professional, with good grammar?
- **factual_grounding**: Does it faithfully represent the source material, or does it hallucinate facts/URLs?
- **overall**: Your holistic quality rating.

Also provide brief **feedback** (2-3 sentences) with actionable suggestions.
"""


def evaluate_digest(
    topic: str,
    approved_articles: list[dict],
    digest_markdown: str,
    settings: Settings,
    judge_model: str | None = None,
) -> dict:
    """
    Run LLM-as-a-Judge evaluation on a generated digest.

    Args:
        topic: The user's original research topic.
        approved_articles: The articles that were fed to the content writer.
        digest_markdown: The final generated markdown.
        settings: App settings (for LLM connection info).
        judge_model: Optional alternate model name to use as the judge.
                     If None, uses the same model as the pipeline.

    Returns:
        A dict with scores and feedback.
    """
    # Format the source articles for context
    articles_text = ""
    for idx, art in enumerate(approved_articles, 1):
        articles_text += (
            f"Article {idx}:\n"
            f"  Title: {art.get('title', 'Untitled')}\n"
            f"  URL: {art.get('url', '#')}\n"
            f"  Snippet: {art.get('snippet', '')[:300]}\n\n"
        )

    human_prompt = (
        f"## Topic\n{topic}\n\n"
        f"## Source Articles\n{articles_text}\n"
        f"## Generated Digest\n```markdown\n{digest_markdown}\n```\n\n"
        f"Evaluate the digest now."
    )

    model_name = judge_model or settings.llm_model

    llm = ChatOllama(
        base_url=settings.ollama_base_url,
        model=model_name,
        temperature=0.1,  # low temp for consistent evaluation
    )

    structured_llm = llm.with_structured_output(DigestScore)

    try:
        result = structured_llm.invoke([
            SystemMessage(content=EVAL_SYSTEM_PROMPT),
            HumanMessage(content=human_prompt),
        ])
        return {
            "judge_model": model_name,
            "relevance": result.relevance,
            "completeness": result.completeness,
            "writing_quality": result.writing_quality,
            "factual_grounding": result.factual_grounding,
            "overall": result.overall,
            "feedback": result.feedback,
        }
    except Exception as e:
        return {
            "judge_model": model_name,
            "error": str(e),
            "relevance": 0,
            "completeness": 0,
            "writing_quality": 0,
            "factual_grounding": 0,
            "overall": 0,
            "feedback": f"Evaluation failed: {e}",
        }
