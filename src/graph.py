from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from config import Settings
from models import GraphState
from nodes.supervisor import supervisor_node
from nodes.news_hunter import news_hunter_node
from nodes.approval import approval_node
from nodes.content_writer import content_writer_node

def build_graph(settings: Settings):
    builder = StateGraph(GraphState)

    # Add nodes
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("news_hunter", news_hunter_node)
    builder.add_node("approval", approval_node)
    builder.add_node("content_writer", content_writer_node)

    # Edges
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        lambda s: s["next_step"],
        {
            "news_hunter": "news_hunter",
            "content_writer": "content_writer",
            "FINISH": END,
        },
    )
    builder.add_edge("news_hunter", "approval")
    builder.add_edge("approval", "supervisor")      # loop back
    builder.add_edge("content_writer", "supervisor") # loop back

    checkpointer = MemorySaver()
    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["approval"],   # ← HITL pause point
    )

    