"""
yachay jobs estimate / cancel / metrics / extend-storage commands.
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


# --------------------------------------------------------------------------
# estimate — cost and queue ETA before submitting
# --------------------------------------------------------------------------

def cmd_jobs_estimate(
    client: CLIApiClient,
    model_slug: str,
    dataset_size_mb: float,
    tune_type: str = "lora",
    epochs: int = 3,
    scheduling_mode: str = "flex_start",
    json_output: bool = False,
) -> None:
    """Estimate cost and queue ETA for a fine-tuning job.

    Calls POST /jobs/estimate. Returns a price estimate, queue position,
    and expected wait time BEFORE you commit budget.
    """
    payload: dict = {
        "model_slug": model_slug,
        "dataset_size_mb": dataset_size_mb,
        "tune_type": tune_type,
        "epochs": epochs,
        "scheduling_mode": scheduling_mode,
    }

    with console.status("[bold]Fetching estimate..."):
        result = client.estimate_job(payload)

    if json_output:
        console.print_json(json.dumps(result))
        return

    queue_pos = result.get("queue_position")
    est_wait = result.get("estimated_wait_seconds")
    price = result.get("estimated_price_usd")
    duration = result.get("estimated_duration_minutes")

    if price is not None:
        cost_str = f"${price:.2f}"
    else:
        cost_str = "—"

    queue_str = f"#{queue_pos}" if queue_pos is not None else "—"
    if est_wait:
        mins = est_wait // 60
        queue_str += f" (~{mins}m wait)" if mins else f" (~{est_wait}s wait)"

    dur_str = "—"
    if duration is not None:
        duration_int = int(duration)
        hours, mins = divmod(duration_int, 60)
        if hours:
            dur_str = f"~{hours}h {mins}m"
        else:
            dur_str = f"~{mins}m"

    console.print(
        Panel(
            f"[bold]Model:[/bold]            {model_slug}\n"
            f"[bold]Dataset size:[/bold]     {dataset_size_mb:.2f} MB\n"
            f"[bold]Tune type:[/bold]        {tune_type}\n"
            f"[bold]Epochs:[/bold]           {epochs}\n"
            f"[bold]Scheduling mode:[/bold]  {scheduling_mode}\n"
            f"[bold]Estimated cost:[/bold]   [green]{cost_str}[/green]\n"
            f"[bold]Queue position:[/bold]   {queue_str}\n"
            f"[bold]Training time:[/bold]    {dur_str}",
            title="Job Estimate",
            expand=False,
        )
    )
    console.print(
        "\n[dim]Ready? Run:[/dim] "
        f"[cyan]yachay jobs submit --model {model_slug} ... --agreed-max-usd <N>[/cyan]"
    )


# --------------------------------------------------------------------------
# cancel — stop a running/queued job
# --------------------------------------------------------------------------

def cmd_jobs_cancel(
    client: CLIApiClient,
    job_id: str,
    yes: bool = False,
    json_output: bool = False,
) -> None:
    """Cancel a fine-tuning job.

    Calls POST /jobs/{id}/cancel. Prompts for confirmation unless --yes.
    Displays final cost and refund details.
    """
    if not yes and not json_output:
        confirmed = typer.confirm(f"Cancel job {job_id}?")
        if not confirmed:
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit()

    with console.status("[bold]Cancelling job..."):
        result = client.cancel_job(job_id)

    if json_output:
        console.print_json(json.dumps(result))
        return

    status = result.get("status", "cancelled")
    consumed = result.get("consumed_cost_usd")
    invoice = result.get("final_invoice_usd")
    # B3: use real CancelResponse fields — bond_forfeited_usd, total_charged_usd,
    # cancel_invoice_id.  The old refund_usd field does not exist in the schema.
    bond_forfeited = result.get("bond_forfeited_usd")
    total_charged = result.get("total_charged_usd")
    cancel_invoice_id = result.get("cancel_invoice_id")

    lines = [
        f"[bold]Job ID:[/bold]         [cyan]{job_id}[/cyan]",
        f"[bold]Status:[/bold]         [dim]{status}[/dim]",
    ]
    if consumed is not None:
        lines.append(f"[bold]Compute charge (incl. markup):[/bold]  ${consumed:.4f}")
    if invoice is not None:
        lines.append(f"[bold]Final charge:[/bold]   ${invoice:.4f}")
    if bond_forfeited is not None and bond_forfeited > 0:
        lines.append(f"[bold]Bond forfeited:[/bold] ${bond_forfeited:.2f}")
    if total_charged is not None:
        lines.append(f"[bold]Total charged:[/bold]  [yellow]${total_charged:.2f}[/yellow]")
    if cancel_invoice_id:
        lines.append(f"[bold]Invoice:[/bold]        {cancel_invoice_id}")

    console.print(Panel("\n".join(lines), title="Job Cancelled", expand=False))


# --------------------------------------------------------------------------
# metrics — training loss curve
# --------------------------------------------------------------------------

def cmd_jobs_metrics(
    client: CLIApiClient,
    job_id: str,
    json_output: bool = False,
) -> None:
    """Show training metrics (loss curve) for a job.

    Calls GET /jobs/{id}/metrics. Returns loss per step/epoch.
    Only available after training has started.
    """
    with console.status("[bold]Fetching metrics..."):
        result = client.get_job_metrics(job_id)

    if json_output:
        console.print_json(json.dumps(result))
        return

    available = result.get("available", False)
    if not available:
        console.print(
            "[yellow]Metrics not yet available.[/yellow] "
            "They appear once training starts."
        )
        return

    loss_curve = result.get("loss_curve", [])
    final_val_loss = result.get("final_val_loss")
    final_train_loss = result.get("final_train_loss")
    total_steps = len(loss_curve) if loss_curve else None

    table = Table(title=f"Training Metrics — {job_id}")
    table.add_column("Step", style="dim", justify="right")
    table.add_column("Train Loss", justify="right")
    val_col_added = any("eval_loss" in p for p in loss_curve if isinstance(p, dict))
    if val_col_added:
        table.add_column("Eval Loss", justify="right")

    for point in loss_curve:
        if not isinstance(point, dict):
            continue
        step = str(point.get("step", "—"))
        train_loss = point.get("train_loss")
        eval_loss = point.get("eval_loss")
        train_str = f"{train_loss:.4f}" if train_loss is not None else "—"
        if val_col_added:
            eval_str = f"{eval_loss:.4f}" if eval_loss is not None else "—"
            table.add_row(step, train_str, eval_str)
        else:
            table.add_row(step, train_str)

    if loss_curve:
        console.print(table)
    else:
        console.print("[dim]No loss curve data yet.[/dim]")

    summary_lines = []
    if total_steps:
        summary_lines.append(f"Total steps: {total_steps}")
    if final_train_loss is not None:
        summary_lines.append(f"Final train loss: {final_train_loss:.4f}")
    if final_val_loss is not None:
        summary_lines.append(f"Final val loss:   {final_val_loss:.4f}")

    if summary_lines:
        console.print("\n" + "  ".join(summary_lines))


# --------------------------------------------------------------------------
# extend-storage — keep adapter alive longer
# --------------------------------------------------------------------------

def cmd_jobs_extend_storage(
    client: CLIApiClient,
    job_id: str,
    additional_months: int = 1,
    yes: bool = False,
    json_output: bool = False,
) -> None:
    """Extend adapter storage for a completed job.

    Calls POST /jobs/{id}/extend-storage. Charges the card on file and
    returns the new expiry date.
    """
    # B2: confirm before charging — bypass with --yes or --json (scripted use)
    if not yes and not json_output:
        confirmed = typer.confirm(
            f"Extend storage for job {job_id} by {additional_months} month(s)? "
            "Your card on file will be charged immediately."
        )
        if not confirmed:
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit()

    with console.status("[bold]Extending storage..."):
        result = client.extend_job_storage(job_id, additional_months)

    if json_output:
        console.print_json(json.dumps(result))
        return

    new_expiry = result.get("new_expires_at", "—")
    charge = result.get("charge_usd")
    invoice_id = result.get("stripe_invoice_id", "")

    lines = [
        f"[bold]Job ID:[/bold]          [cyan]{job_id}[/cyan]",
        f"[bold]Extended by:[/bold]     {additional_months} month(s)",
        f"[bold]New expiry:[/bold]      [green]{new_expiry}[/green]",
    ]
    if charge is not None:
        lines.append(f"[bold]Charged:[/bold]         ${charge:.2f}")
    if invoice_id:
        lines.append(f"[bold]Invoice:[/bold]         {invoice_id}")

    console.print(Panel("\n".join(lines), title="Storage Extended", expand=False))
