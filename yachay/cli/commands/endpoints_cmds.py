"""
yachay endpoints deploy / list / status / undeploy / api-keys commands.
"""

from __future__ import annotations

import json
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ..api import CLIApiClient

console = Console()
err_console = Console(stderr=True)


def _endpoint_status_color(status: str) -> str:
    mapping = {
        "deploying": "[yellow]deploying[/yellow]",
        "running": "[green]running[/green]",
        "scaling_down": "[dim]scaling_down[/dim]",
        "stopped": "[dim]stopped[/dim]",
        "failed": "[red]failed[/red]",
        "stopping": "[dim]stopping[/dim]",
    }
    return mapping.get(status.lower() if status else "", status)


# --------------------------------------------------------------------------
# deploy
# --------------------------------------------------------------------------

def cmd_endpoints_deploy(
    client: CLIApiClient,
    job_id: str,
    display_name: str,
    idle_timeout_minutes: int = 15,
    yes: bool = False,
    json_output: bool = False,
) -> None:
    """Deploy a fine-tuned adapter to hosted inference.

    Calls POST /infer/endpoints. The server creates an endpoint in
    'deploying' status; poll with ``yachay endpoints status`` to track.
    Returns 503 when hosted inference is not yet available (flag off).
    """
    payload = {
        "job_id": job_id,
        "display_name": display_name,
        "idle_timeout_minutes": idle_timeout_minutes,
    }

    # Item 6: disclose ongoing per-token billing and require confirmation
    if not yes and not json_output:
        console.print(
            "[yellow]Warning:[/yellow] A running endpoint accrues per-token charges "
            "until you run `yachay endpoints undeploy`. This billing continues even "
            "when no requests are being made (until idle timeout triggers scale-down).\n"
        )
        confirmed = typer.confirm("Deploy endpoint and accept per-token billing?")
        if not confirmed:
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit()
    elif not json_output:
        console.print(
            "[dim]Note: a running endpoint accrues per-token charges until you run "
            "`yachay endpoints undeploy`.[/dim]\n"
        )

    with console.status("[bold]Deploying endpoint..."):
        result = client.endpoints_deploy(payload)

    if json_output:
        console.print_json(json.dumps(result))
        return

    ep_id = result.get("endpoint_id", "—")
    status = result.get("status", "—")
    infer_url = result.get("inference_url", "—")

    console.print(
        Panel(
            f"[bold]Endpoint ID:[/bold]    [cyan]{ep_id}[/cyan]\n"
            f"[bold]Status:[/bold]         {_endpoint_status_color(status)}\n"
            f"[bold]Job ID:[/bold]         {job_id}\n"
            f"[bold]Display name:[/bold]   {display_name}\n"
            f"[bold]Inference URL:[/bold]  {infer_url}",
            title="Endpoint Deploying",
            expand=False,
        )
    )
    console.print(
        f"\n[bold]Track progress:[/bold] [cyan]yachay endpoints status {ep_id}[/cyan]"
    )


# --------------------------------------------------------------------------
# list
# --------------------------------------------------------------------------

def cmd_endpoints_list(
    client: CLIApiClient,
    limit: int = 20,
    cursor: Optional[str] = None,
    json_output: bool = False,
) -> None:
    """List your deployed inference endpoints.

    Calls GET /infer/endpoints.
    """
    result = client.endpoints_list(limit=limit, cursor=cursor)

    if json_output:
        console.print_json(json.dumps(result))
        return

    endpoints = result.get("endpoints", [])
    next_cursor = result.get("next_cursor")

    if not endpoints:
        console.print("[dim]No endpoints found.[/dim]")
        return

    table = Table(title="Hosted Inference Endpoints")
    table.add_column("Endpoint ID", style="cyan")
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("Job ID")
    table.add_column("Tokens Out")
    table.add_column("Billed")

    for ep in endpoints:
        table.add_row(
            ep.get("endpoint_id", "—"),
            ep.get("display_name", "—"),
            _endpoint_status_color(ep.get("status", "—")),
            ep.get("job_id", "—"),
            str(ep.get("total_output_tokens", 0)),
            f"${ep.get('total_billed_usd', 0.0):.4f}",
        )

    console.print(table)
    if next_cursor:
        # N4: show the actual cursor value so the user can paginate
        console.print(f"\n[dim]More results available. Use --cursor {next_cursor}[/dim]")


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------

def cmd_endpoints_status(
    client: CLIApiClient,
    endpoint_id: str,
    json_output: bool = False,
) -> None:
    """Show status of a specific endpoint.

    Calls GET /infer/endpoints/{id}.
    """
    result = client.endpoints_get(endpoint_id)

    if json_output:
        console.print_json(json.dumps(result))
        return

    lines = [
        f"[bold]Endpoint ID:[/bold]    [cyan]{result.get('endpoint_id', '—')}[/cyan]",
        f"[bold]Display name:[/bold]   {result.get('display_name', '—')}",
        f"[bold]Status:[/bold]         {_endpoint_status_color(result.get('status', '—'))}",
        f"[bold]Job ID:[/bold]         {result.get('job_id', '—')}",
        f"[bold]Base model:[/bold]     {result.get('base_model_slug', '—')}",
        f"[bold]Inference URL:[/bold]  {result.get('inference_url', '—')}",
        f"[bold]Total tokens out:[/bold] {result.get('total_output_tokens', 0)}",
        f"[bold]Total billed:[/bold]   ${result.get('total_billed_usd', 0.0):.4f}",
    ]

    deployed_at = result.get("deployed_at")
    if deployed_at:
        lines.append(f"[bold]Deployed at:[/bold]    {deployed_at}")

    api_key_hint = result.get("api_key_hint")
    if api_key_hint:
        lines.append(f"[bold]Last key hint:[/bold]  •••• {api_key_hint}")

    console.print(Panel("\n".join(lines), title="Endpoint Status", expand=False))


# --------------------------------------------------------------------------
# undeploy
# --------------------------------------------------------------------------

def cmd_endpoints_undeploy(
    client: CLIApiClient,
    endpoint_id: str,
    yes: bool = False,
    json_output: bool = False,
) -> None:
    """Stop (undeploy) a running endpoint.

    Calls POST /infer/endpoints/{id}/undeploy. Prompts for confirmation
    unless --yes is passed.
    """
    if not yes and not json_output:
        confirmed = typer.confirm(
            f"Stop endpoint {endpoint_id}? This will interrupt any in-flight requests."
        )
        if not confirmed:
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit()

    with console.status("[bold]Stopping endpoint..."):
        result = client.endpoints_undeploy(endpoint_id)

    if json_output:
        console.print_json(json.dumps(result))
        return

    status = result.get("status", "—")
    console.print(
        f"[green]Endpoint[/green] [bold]{endpoint_id}[/bold] → {_endpoint_status_color(status)}"
    )


# --------------------------------------------------------------------------
# api-keys (create)
# --------------------------------------------------------------------------

def cmd_endpoints_create_api_key(
    client: CLIApiClient,
    endpoint_id: str,
    json_output: bool = False,
) -> None:
    """Generate an API key for a hosted inference endpoint.

    Calls POST /infer/endpoints/{id}/api-keys. The raw key is returned ONCE
    — it cannot be retrieved again. Store it securely immediately.

    Max 2 keys per endpoint; creating a third rotates out the oldest.
    """
    with console.status("[bold]Generating API key..."):
        result = client.endpoints_create_api_key(endpoint_id)

    if json_output:
        console.print_json(json.dumps(result))
        return

    raw_key = result.get("api_key", "")
    last_four = result.get("last_four", "")
    created_at = result.get("created_at", "")

    console.print(
        Panel(
            f"[bold]API Key:[/bold]     [bold green]{raw_key}[/bold green]\n"
            f"[bold]Hint:[/bold]        •••• {last_four}\n"
            f"[bold]Created:[/bold]     {created_at}\n\n"
            "[yellow]Store this key now — it will not be shown again.[/yellow]",
            title="Endpoint API Key",
            expand=False,
        )
    )
    console.print(
        f"\n[dim]Use with:[/dim] [cyan]X-API-Key: {raw_key}[/cyan] "
        f"on POST /infer/endpoints/{endpoint_id}/chat"
    )
