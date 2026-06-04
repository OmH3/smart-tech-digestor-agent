from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_ollama import ChatOllama

from models import GraphState, Article
from prompts import NEWS_HUNTER_SYSTEM_PROMPT
from tools import get_search_tool

def news_hunter_node(state: GraphState, config: RunnableConfig) -> dict:
    """
    1. Extract `topic` from state.
    2. Invoke search tool.
    3. Parse results into list[Article] dicts.
    4. Return {"raw_articles": articles, "messages": [ai_summary]}.
    """
    settings = config.get("configurable", {}).get("settings")
    if not settings:
        raise ValueError("Settings not provided in config['configurable'].")

    topic = state.get("topic", "")
    
    llm = ChatOllama(
        base_url=settings.ollama_base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
    )
    
    search_tool = get_search_tool(settings)
    llm_with_tools = llm.bind_tools([search_tool])
    
    sys_msg = SystemMessage(content=NEWS_HUNTER_SYSTEM_PROMPT.format(topic=topic))
    
    # 1. Ask the LLM to perform the search
    response = llm_with_tools.invoke([
        sys_msg, 
        HumanMessage(content=f"Please search the web for articles about: {topic}")
    ])
    
    raw_articles = []
    
    # 2. Extract tool calls and invoke the search tool
    if response.tool_calls:
        for tool_call in response.tool_calls:
            if tool_call["name"] == search_tool.name:
                tool_args = tool_call["args"]
                query = tool_args.get("query", topic)
                try:
                    tool_output = search_tool.invoke({"query": query})
                    
                    if isinstance(tool_output, list):
                        for item in tool_output:
                            url = item.get("url", "")
                            if not url or not (url.startswith("http://") or url.startswith("https://")):
                                url = "https://example.com/missing-url"

                            try:
                                article = Article(
                                    title=item.get("title", "Untitled"),
                                    url=url,
                                    snippet=item.get("content", item.get("snippet", "")),
                                    source=item.get("source", "Web Search")
                                )
                                raw_articles.append(article.model_dump())
                            except Exception:
                                continue
                except Exception:
                    pass

    # Fallback to direct tool invocation if the LLM didn't call the tool
    if not raw_articles:
        try:
            tool_output = search_tool.invoke({"query": topic})
            if isinstance(tool_output, list):
                for item in tool_output:
                    url = item.get("url", "")
                    if not url or not (url.startswith("http://") or url.startswith("https://")):
                        url = "https://example.com/missing-url"

                    try:
                        article = Article(
                            title=item.get("title", "Untitled"),
                            url=url,
                            snippet=item.get("content", item.get("snippet", "")),
                            source=item.get("source", "Web Search")
                        )
                        raw_articles.append(article.model_dump())
                    except Exception:
                        continue
        except Exception:
            pass

    # 3. Generate summary message
    summary_text = f"News Hunter found {len(raw_articles)} articles about '{topic}'."
    if raw_articles:
        # Optionally, get a nice summary from the LLM
        summary_prompt = f"I found these articles: {raw_articles}. Summarize the search results in a short paragraph."
        summary_res = llm.invoke([sys_msg, HumanMessage(content=summary_prompt)])
        summary_text = summary_res.content

    return {
        "raw_articles": raw_articles,
        "messages": [AIMessage(content=summary_text)],
    }
