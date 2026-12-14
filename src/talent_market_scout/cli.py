"""Interactive CLI for running Talent Market Scout Agent with HITL pause/resume."""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from talent_market_scout.config import load_settings
from talent_market_scout.graph import build_graph
from talent_market_scout.llm import build_chat_model

console = Console()


def _save_outputs(out_dir: Path, slug: str, state_values: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    brief = state_values.get("market_brief")
    md = state_values.get("markdown_brief", "")
    if brief is not None:
        (out_dir / f"{slug}.json").write_text(
            json.dumps(brief.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    if md:
        (out_dir / f"{slug}.md").write_text(md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent (LangGraph)")
    parser.add_argument("query", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to write JSON and Markdown outputs")
    parser.add_argument("--slug", default="market_brief", help="Output filename stem (without extension)")
    parser.add_argument("--thread-id", default=None, help="Optional LangGraph thread ID")
    args = parser.parse_args()

    settings = load_settings()
    llm = build_chat_model(settings)
    graph = build_graph(llm=llm, settings=settings)

    thread_id = args.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    console.print(Panel(f"[bold]Query:[/bold] {args.query}\n[dim]Thread: {thread_id}[/dim]", title="Talent Market Scout"))
    result = graph.invoke({"raw_query": args.query}, config=config)

    # Handle HITL interrupt(s) cleanly until the graph completes.
    while "__interrupt__" in result:
        interrupt_info = result["__interrupt__"][0].value
        console.print(
            Panel(
                f"[yellow]{interrupt_info.get('reasoning', 'Clarification required.')}[/yellow]",
                title="Pause — Clarifying Questions",
            )
        )
        answers: list[str] = []
        for idx, q in enumerate(interrupt_info.get("questions", []), start=1):
            console.print(f"[bold]{idx}.[/bold] {q}")
            answers.append(console.input("   [cyan]> [/cyan]").strip())
        result = graph.invoke(Command(resume=answers), config=config)

    md = result.get("markdown_brief", "")
    if md:
        console.print(Markdown(md))
    if args.out_dir:
        _save_outputs(args.out_dir, args.slug, result)
        console.print(f"[green]Saved outputs to {args.out_dir / args.slug}.{{json,md}}[/green]")


if __name__ == "__main__":
    main()
