from datetime import datetime
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama

from models import GraphState
from prompts import CONTENT_WRITER_SYSTEM_PROMPT

def content_writer_node(state: GraphState, config: RunnableConfig) -> dict:
    """
    1. Format approved articles into prompt context.
    2. Call LLM with CONTENT_WRITER_SYSTEM_PROMPT.
    3. Return {"digest_markdown": markdown_str, "messages": [ai_msg]}.
    """
    settings = config.get("configurable", {}).get("settings")
    if not settings:
        raise ValueError("Settings not provided in config['configurable'].")

    topic = state.get("topic", "")
    approved = state.get("approved_articles", [])

    # 1. Format approved articles into prompt context
    articles_text = ""
    for idx, article in enumerate(approved, 1):
        title = article.get("title", "Untitled")
        url = article.get("url", "#")
        snippet = article.get("snippet", "")
        source = article.get("source", "Unknown")
        articles_text += f"Article {idx}:\nTitle: {title}\nURL: {url}\nSource: {source}\nSnippet: {snippet}\n\n"

    prompt_content = CONTENT_WRITER_SYSTEM_PROMPT.format(
        topic=topic,
        date=datetime.now().strftime("%Y-%m-%d"),
        approved_articles_text=articles_text,
    )

    # 2. Call LLM
    llm = ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
    )

    sys_msg = SystemMessage(content=prompt_content)
    human_msg = HumanMessage(content="Please generate the newsletter now.")
    
    response = llm.invoke([sys_msg, human_msg])
    markdown_str = response.content

    # 3. Return updated state
    ai_msg = AIMessage(content="Content Writer has generated the markdown digest.")
    
    return {
        "digest_markdown": markdown_str,
        "messages": [ai_msg],
    }
