import os
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from config import Settings
from graph import build_graph
from trace_logger import TraceLogger
from evaluator import evaluate_digest

def run_digest(
    topic: str,
    settings: Settings,
    user_content: list[dict] | None = None,
    eval_enabled: bool = False,
    judge_model: str | None = None,
) -> str:
    """
    1. Build graph.
    2. Stream with {"topic": topic, "messages": [HumanMessage(topic)]}.
    3. When interrupted at 'approval':
       a. Display raw_articles in a Rich table.
       b. Prompt user to select articles (comma-separated indices).
       c. Update state with approved_articles.
       d. Resume graph via Command(resume=True).
    4. When graph reaches END, extract digest_markdown.
    5. Optionally evaluate with LLM-as-a-Judge.
    6. Save to `output/<topic>_digest.md` and print.
    """
    console = Console()
    tracer = TraceLogger(topic)
    graph = build_graph(settings)
    
    thread_id = str(uuid.uuid4())
    config = {
        "configurable": {
            "thread_id": thread_id,
            "settings": settings,
        }
    }

    inputs = {
        "topic": topic,
        "messages": [HumanMessage(content=f"Research topic: {topic}")],
        "user_content": user_content or [],
        "raw_articles": [],
        "approved_articles": user_content or [],
        "digest_markdown": "",
        "next_step": "",
    }

    tracer.log_event("GRAPH_START", f"Thread: {thread_id} | Model: {settings.llm_model}")

    # Run the graph until the interrupt
    for event in graph.stream(inputs, config=config, stream_mode="values"):
        # Log each state transition
        next_step = event.get("next_step", "")
        if next_step:
            tracer.log_node_entry("supervisor", event)
            tracer.log_node_exit("supervisor", {"next_step": next_step})

    state_info = graph.get_state(config)
    
    if state_info.next and "approval" in state_info.next:
        tracer.log_event("HITL_INTERRUPT", "Graph paused at approval node")
        raw_articles = state_info.values.get("raw_articles", [])
        
        if not raw_articles:
            console.print("[yellow]No articles found. Continuing...[/yellow]")
            tracer.log_event("NO_ARTICLES", "No raw articles found — resuming with empty selection")
            graph.update_state(config, {"approved_articles": []})
            for event in graph.stream(Command(resume=True), config=config, stream_mode="values"):
                pass
        else:
            table = Table(title="Select Articles to include in the Digest")
            table.add_column("Index", style="cyan", no_wrap=True)
            table.add_column("Title", style="bold white")
            table.add_column("Source", style="green")
            table.add_column("Snippet", style="dim")

            for idx, art in enumerate(raw_articles):
                table.add_row(
                    str(idx),
                    art.get("title", ""),
                    art.get("source", ""),
                    art.get("snippet", "")[:100] + "...",
                )

            console.print(table)
            console.print("\n[bold yellow]Curation Command Prompt:[/bold yellow]")
            console.print("Enter comma-separated indices (e.g., [green]0,2,3[/green]) or '[green]all[/green]'.")
            
            user_input = input("Selection > ").strip()
            
            selected_articles = []
            if user_input.lower() == "all":
                selected_articles = raw_articles
            else:
                indices = []
                for x in user_input.split(","):
                    try:
                        indices.append(int(x.strip()))
                    except ValueError:
                        continue
                selected_articles = [
                    raw_articles[i] for i in indices if 0 <= i < len(raw_articles)
                ]

            console.print(f"[bold green]Approved {len(selected_articles)} articles.[/bold green]\n")
            tracer.log_event("HITL_SELECTION", f"User approved {len(selected_articles)} of {len(raw_articles)} articles")
            
            # Update state with approved articles
            graph.update_state(config, {"approved_articles": selected_articles})
            
            # Resume the graph
            tracer.log_event("GRAPH_RESUME", "Resuming after HITL approval")
            for event in graph.stream(Command(resume=True), config=config, stream_mode="values"):
                pass

    # Extract final digest markdown
    state_info = graph.get_state(config)
    digest_markdown = state_info.values.get("digest_markdown", "")
    approved_articles = state_info.values.get("approved_articles", [])
    
    if digest_markdown:
        os.makedirs("output", exist_ok=True)
        filename = f"output/{topic.lower().replace(' ', '_')}_digest.md"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(digest_markdown)
            
        console.print("\n[bold green]Success! Tech Digest generated:[/bold green]")
        console.print(f"Saved to: [cyan]{filename}[/cyan]\n")
        console.print(Markdown(digest_markdown))

        tracer.log_event("DIGEST_SAVED", f"Output: {filename}")

        # ── LLM-as-a-Judge Evaluation ──
        if eval_enabled:
            console.print("\n[bold yellow]Running LLM-as-a-Judge evaluation...[/bold yellow]")
            eval_result = evaluate_digest(
                topic=topic,
                approved_articles=approved_articles,
                digest_markdown=digest_markdown,
                settings=settings,
                judge_model=judge_model,
            )
            tracer.log_eval(eval_result)

            # Print eval results in a Rich table
            eval_table = Table(title="Digest Evaluation (LLM-as-a-Judge)", show_lines=True)
            eval_table.add_column("Criterion", style="bold cyan")
            eval_table.add_column("Score", style="bold white", justify="center")

            for criterion in ["relevance", "completeness", "writing_quality", "factual_grounding", "overall"]:
                score = eval_result.get(criterion, 0)
                color = "green" if score >= 7 else "yellow" if score >= 4 else "red"
                eval_table.add_row(criterion.replace("_", " ").title(), f"[{color}]{score}/10[/{color}]")

            console.print(eval_table)

            feedback = eval_result.get("feedback", "")
            if feedback:
                console.print(f"\n[bold]Judge Feedback:[/bold] {feedback}")

            judge_model_name = eval_result.get("judge_model", "unknown")
            console.print(f"[dim]Judge model: {judge_model_name}[/dim]\n")

        tracer.log_event("GRAPH_END", "Pipeline completed successfully")
        console.print(f"[dim]Trace log: {tracer.filepath}[/dim]")
    else:
        tracer.log_event("GRAPH_END", "Pipeline completed — no digest generated")
        console.print("[red]Failed to generate tech digest markdown.[/red]")

    return digest_markdown
