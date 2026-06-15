"""
yachay infer playground command.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Optional

import httpx as _httpx
from rich.console import Console
from rich.panel import Panel

from ..api import CLIApiClient

console = Console()
err_console = Console(stderr=True)

_POLL_INTERVAL = 2.0
# F2: terminal status set as a module-level constant
_TERMINAL_STATUSES = frozenset({"completed", "failed", "expired"})
# F2: hard deadline for playground polling (seconds)
_POLL_DEADLINE_SECONDS = 600


# --------------------------------------------------------------------------
# playground — one-shot inference session
# --------------------------------------------------------------------------

def cmd_infer_playground(
    client: CLIApiClient,
    prompt: str,
    job_id: Optional[str] = None,
    model_slug: Optional[str] = None,
    system_prompt: Optional[str] = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    compare_base: bool = False,
    json_output: bool = False,
) -> None:
    """Run a prompt through the inference playground.

    Provide exactly one of --job-id (fine-tuned adapter) or --model (base model).

    1. POSTs to POST /infer/playground to create a session.
    2. Polls GET /infer/playground/{token_id} every 2s until completed/failed.
    3. Prints the response (and base comparison if available).

    The server returns 503 when the playground feature flag is off.
    """
    if bool(job_id) == bool(model_slug):
        err_console.print(
            "[red]Error:[/red] Provide exactly one of --job-id or --model."
        )
        raise __import__("typer").Exit(code=2)

    payload: dict = {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "compare_base": compare_base,
    }
    if job_id:
        payload["job_id"] = job_id
    else:
        payload["model_slug"] = model_slug

    if system_prompt:
        payload["system_prompt"] = system_prompt

    # Item 11c: disclose billing with clear immediacy warning
    if not json_output:
        console.print(
            "[yellow]Note:[/yellow] Billing starts immediately when the session is created "
            "(per GPU-second / per-token). "
            "Check `yachay billing` after your session.\n"
        )

    with console.status("[bold]Creating playground session..."):
        session = client.playground_create(payload)

    token_id = session.get("token_id", "")
    estimated_warmup = session.get("estimated_warmup_seconds", 30)

    if json_output:
        # Poll to completion then return full result as JSON
        result = _poll_playground(client, token_id, estimated_warmup, quiet=True)
        console.print_json(json.dumps(result))
        return

    console.print(
        f"[green]Session created:[/green] [bold]{token_id}[/bold] "
        f"(warmup ~{estimated_warmup}s)"
    )

    result = _poll_playground(client, token_id, estimated_warmup, quiet=False)

    status = result.get("status", "")
    if status == "completed":
        lines = []
        tuned = result.get("response_tuned")
        base = result.get("response_base")
        billed = result.get("billed_usd")
        input_tok = result.get("input_tokens")
        output_tok = result.get("output_tokens")

        if tuned:
            lines.append(f"[bold]Response (tuned):[/bold]\n{tuned}")
        if base:
            lines.append(f"\n[bold]Response (base):[/bold]\n{base}")
        if billed is not None:
            tok_str = (
                f"  input={input_tok}, output={output_tok}"
                if input_tok is not None else ""
            )
            lines.append(f"\n[dim]Billed: ${billed:.4f}{tok_str}[/dim]")

        console.print(Panel("\n".join(lines), title="Playground Result", expand=False))
    else:
        error_msg = result.get("error_message", "")
        err_console.print(
            f"[red]Playground session ended with status:[/red] {status}"
            + (f"\n{error_msg}" if error_msg else "")
        )


def _poll_playground(
    client: CLIApiClient,
    token_id: str,
    estimated_warmup: int,
    quiet: bool = False,
) -> dict:
    """Poll GET /infer/playground/{token_id} until terminal status.

    F2: applies a hard 600-second deadline and handles KeyboardInterrupt
    gracefully so the poll loop can never hang forever.
    """
    import typer as _typer

    deadline = time.monotonic() + _POLL_DEADLINE_SECONDS
    try:
        while True:
            if time.monotonic() >= deadline:
                if not quiet:
                    console.print()
                err_console.print(
                    f"[red]Error:[/red] Playground session {token_id!r} did not complete "
                    f"within {_POLL_DEADLINE_SECONDS}s."
                )
                raise _typer.Exit(code=1)

            # Item 11b: retry on transient network errors instead of traceback
            try:
                result = client.playground_poll(token_id)
            except _httpx.RequestError as net_exc:
                if not quiet:
                    err_console.print(
                        f"[yellow]Network error (retrying):[/yellow] {net_exc}"
                    )
                time.sleep(_POLL_INTERVAL)
                continue
            status = result.get("status", "")

            if not quiet:
                queue_pos = result.get("queue_position")
                est_wait = result.get("estimated_wait_seconds")
                if queue_pos is not None:
                    wait_str = f" (~{est_wait}s)" if est_wait else ""
                    console.print(
                        f"  [dim]Queue position #{queue_pos}{wait_str}[/dim]",
                        end="\r",
                    )
                elif status == "warming_up":
                    console.print(f"  [dim]Warming up model…[/dim]", end="\r")
                elif status == "running":
                    console.print(f"  [dim]Running inference…[/dim]", end="\r")

            if status in _TERMINAL_STATUSES:
                if not quiet:
                    console.print()  # newline after \r
                return result

            time.sleep(_POLL_INTERVAL)
    except KeyboardInterrupt:
        if not quiet:
            console.print()
        # Item 11a: exit 130 (standard signal-interrupt exit code) and warn
        # that server-side billing may still be running.
        err_console.print(
            "[yellow]Warning:[/yellow] Playground session interrupted. "
            "The server-side session may still be billed until it times out. "
            "Run `yachay billing` to check your usage."
        )
        raise _typer.Exit(code=130)
