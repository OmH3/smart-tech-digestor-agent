from langchain_community.tools import TavilySearchResults
from config import Settings

def get_search_tool(settings: Settings) -> TavilySearchResults:
    return TavilySearchResults(
        max_results=settings.max_search_results,
        include_answer=False,
        include_raw_content=False,
    )
