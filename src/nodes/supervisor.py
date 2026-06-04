from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama

from models import GraphState, RouteDecision
from prompts import SUPERVISOR_SYSTEM_PROMPT


def supervisor_node(state: GraphState, config: RunnableConfig) -> dict:
    """
    1. Build a summary of current state for the LLM.
    2. Call LLM with structured output → RouteDecision.
    3. Return {"next_step": decision.next_worker, "messages": [ai_msg]}.
    """
    settings = config.get("configurable", {}).get("settings")
    if not settings:
        raise ValueError("Settings not provided in config['configurable'].")

    topic = state.get("topic", "")
    raw_articles = state.get("raw_articles", [])
    approved_articles = state.get("approved_articles", [])
    digest_markdown = state.get("digest_markdown", "")
    has_digest = bool(digest_markdown)

    # If user provided content directly → skip search, go to content_writer
    user_content = state.get("user_content", [])
    if user_content and not has_digest:
        return {
            "next_step": "content_writer",
            "messages": [AIMessage(content="User provided content directly. Skipping search, routing to content_writer.")],
        }

    num_raw_articles = len(raw_articles) if raw_articles else 0
    num_approved_articles = len(approved_articles) if approved_articles else 0
    has_digest = bool(digest_markdown)

    prompt = SUPERVISOR_SYSTEM_PROMPT.format(
        topic=topic,
        has_user_content=bool(user_content),
        num_raw_articles=num_raw_articles,
        num_approved_articles=num_approved_articles,
        has_digest=has_digest,
    )

    llm = ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
    )

    structured_llm = llm.with_structured_output(RouteDecision)
    decision = structured_llm.invoke(prompt)

    ai_msg = AIMessage(content=f"Routing decision: {decision.next_worker}. Reasoning: {decision.reasoning}")

    return {
        "next_step": decision.next_worker,
        "messages": [ai_msg]
    }
