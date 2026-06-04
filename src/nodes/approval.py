from langchain_core.runnables import RunnableConfig
from models import GraphState

def approval_node(state: GraphState, config: RunnableConfig) -> dict:
    """
    Reads `raw_articles`, expects `approved_articles` to have been
    injected into state via `graph.update_state()` before resuming.
    Returns {"approved_articles": state["approved_articles"]}.
    """
    # The actual user interaction is handled by the runner before the graph resumes.
    # By the time this node runs, state["approved_articles"] should be populated.
    approved = state.get("approved_articles", [])
    
    return {
        "approved_articles": approved
    }
