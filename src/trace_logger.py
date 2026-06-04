"""
Trace Logger — writes structured node/agent state transitions to a .txt log file.

Every node entry, exit, and state snapshot is recorded with timestamps so you
can reconstruct the full execution flow offline.
"""

import os
from datetime import datetime


class TraceLogger:
    """Append-only logger that writes node transitions and state snapshots to a .txt file."""

    def __init__(self, topic: str, log_dir: str = "logs"):
        os.makedirs(log_dir, exist_ok=True)
        safe_topic = topic.lower().replace(" ", "_")[:50]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = os.path.join(log_dir, f"trace_{safe_topic}_{timestamp}.txt")
        self._write_header(topic)

    def _write_header(self, topic: str) -> None:
        with open(self.filepath, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write(f"  SMART TECH DIGEST — TRACE LOG\n")
            f.write(f"  Topic    : {topic}\n")
            f.write(f"  Started  : {datetime.now().isoformat()}\n")
            f.write("=" * 80 + "\n\n")

    def _append(self, text: str) -> None:
        with open(self.filepath, "a", encoding="utf-8") as f:
            f.write(text)

    def log_node_entry(self, node_name: str, state_snapshot: dict | None = None) -> None:
        """Log when a node begins execution."""
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self._append(f"[{ts}] ▶ ENTER  node: {node_name}\n")
        if state_snapshot:
            self._log_state_snapshot(state_snapshot)

    def log_node_exit(self, node_name: str, output: dict | None = None) -> None:
        """Log when a node finishes and what it returned."""
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self._append(f"[{ts}] ◀ EXIT   node: {node_name}\n")
        if output:
            for key, value in output.items():
                display = _summarize_value(value)
                self._append(f"           ↳ {key}: {display}\n")
        self._append("\n")

    def log_event(self, event: str, details: str = "") -> None:
        """Log a free-form event (interrupt, resume, user action, etc.)."""
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self._append(f"[{ts}] ● EVENT  {event}\n")
        if details:
            self._append(f"           {details}\n")
        self._append("\n")

    def log_eval(self, eval_result: dict) -> None:
        """Log an LLM-as-a-Judge evaluation result."""
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self._append(f"\n{'─' * 80}\n")
        self._append(f"[{ts}] ★ EVALUATION (LLM-as-a-Judge)\n")
        self._append(f"{'─' * 80}\n")
        for key, value in eval_result.items():
            self._append(f"  {key}: {value}\n")
        self._append(f"{'─' * 80}\n\n")

    def _log_state_snapshot(self, state: dict) -> None:
        self._append(f"           State snapshot:\n")
        for key, value in state.items():
            if key == "messages":
                self._append(f"             messages: [{len(value)} message(s)]\n")
            else:
                display = _summarize_value(value)
                self._append(f"             {key}: {display}\n")


def _summarize_value(value) -> str:
    """Create a concise string representation of a state value."""
    if isinstance(value, list):
        if len(value) == 0:
            return "[]"
        if len(value) > 0 and isinstance(value[0], dict):
            titles = [item.get("title", "?") for item in value[:3]]
            suffix = f" ... +{len(value) - 3} more" if len(value) > 3 else ""
            return f"[{', '.join(titles)}{suffix}]"
        return f"[{len(value)} items]"
    if isinstance(value, str):
        if len(value) > 120:
            return f'"{value[:120]}..."'
        return f'"{value}"'
    return str(value)
