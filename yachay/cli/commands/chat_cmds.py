"""
yachay chat command — one-shot and interactive REPL.
"""

from __future__ import annotations

import json
import sys
from typing import List, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from ..api import CLIApiClient

console = Console()
err_console = Console(stderr=True)


def cmd_chat(
    client: CLIApiClient,
    model: str,
    prompt: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    json_output: bool = False,
) -> None:
    """Chat with a model.

    One-shot mode: pass --prompt "your question".
    Interactive REPL: omit --prompt to enter a back-and-forth conversation.
    Type 'exit' or 'quit' to leave the REPL. Press Ctrl-C or Ctrl-D to exit.
    """
    if prompt is not None:
        # One-shot mode
        messages = [{"role": "user", "content": prompt}]
        with console.status("[bold]Thinking...[/bold]"):
            result = client.chat_completion(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        _render_result(result, json_output=json_output)
        return

    # Interactive REPL mode
    console.print(
        f"[bold]Yachay Chat[/bold] — model: [cyan]{model}[/cyan]\n"
        "Type [dim]exit[/dim] or [dim]quit[/dim] to leave. "
        "Press Ctrl-C or Ctrl-D to exit.\n"
    )
    history: List[dict] = []

    while True:
        try:
            user_input = console.input("[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye.[/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            console.print("[dim]Bye.[/dim]")
            break

        history.append({"role": "user", "content": user_input})

        with console.status("[dim]Thinking...[/dim]"):
            try:
                result = client.chat_completion(
                    model=model,
                    messages=history,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
            except Exception as exc:
                err_console.print(f"[red]Error:[/red] {exc}")
                # Remove the failed user message from history
                history.pop()
                continue

        choices = result.get("choices", [])
        if choices:
            content = choices[0].get("message", {}).get("content", "")
            history.append({"role": "assistant", "content": content})
            console.print(f"\n[bold blue]Assistant:[/bold blue]")
            console.print(Markdown(content))
            console.print()
        else:
            err_console.print("[yellow]Warning:[/yellow] Empty response from model.")


def _render_result(result: dict, json_output: bool = False) -> None:
    if json_output:
        console.print_json(json.dumps(result))
        return

    choices = result.get("choices", [])
    if choices:
        content = choices[0].get("message", {}).get("content", "")
        console.print(Markdown(content))
    else:
        console.print("[dim](empty response)[/dim]")

    usage = result.get("usage", {})
    if usage:
        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0)
        tt = usage.get("total_tokens", 0)
        console.print(
            f"\n[dim]Tokens: {pt} prompt + {ct} completion = {tt} total[/dim]"
        )
