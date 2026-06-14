"""
yachay jobs submit / list / status / download commands.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import httpx as _httpx
import typer
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from ..api import CLIApiClient
from ..._exceptions import APIError  # yachay/cli/commands/ → ../../_exceptions = yachay._exceptions

console = Console()
err_console = Console(stderr=True)

# Poll interval for --watch
_POLL_INTERVAL = 5.0

# F5: terminal statuses for --watch (constant at module level)
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


# --------------------------------------------------------------------------
# Submit
# --------------------------------------------------------------------------

def cmd_jobs_submit(
    client: CLIApiClient,
    model_slug: str,
    dataset: Path,
    agreed_max_usd: float,
    model_name: str,
    tune_type: str = "lora",
    epochs: int = 3,
    scheduling_mode: str = "flex_start",
    task_type: Optional[str] = None,
    learning_rate: Optional[float] = None,
    lora_rank: Optional[int] = None,
    warmup_ratio: Optional[float] = None,
    yes: bool = False,
    json_output: bool = False,
) -> None:
    """Submit a fine-tuning job.

    Performs: POST /jobs/estimate (show cost + confirm), then POST /jobs
    (get job_id + upload_url), then PUT dataset to GCS.
    """
    dataset = dataset.expanduser()
    if not dataset.exists():
        err_console.print(f"[red]Error:[/red] Dataset file not found: {dataset}")
        raise typer.Exit(code=2)

    if not dataset.suffix in (".jsonl", ".json"):
        err_console.print(
            "[yellow]Warning:[/yellow] Dataset file does not have a .jsonl extension. "
            "Ensure it is JSONL format."
        )

    dataset_size_mb = round(dataset.stat().st_size / (1024 * 1024), 4)

    # B1: call estimate first, show cost, require confirmation
    estimate_payload: dict = {
        "model_slug": model_slug,
        "tune_type": tune_type,
        "epochs": epochs,
        "dataset_size_mb": dataset_size_mb,
        "scheduling_mode": scheduling_mode,
    }

    estimate_ok = False
    try:
        with console.status("[bold]Fetching cost estimate..."):
            est = client.estimate_job(estimate_payload)

        est_price = est.get("estimated_price_usd")
        max_charge = est.get("max_charge_usd")

        if not json_output:
            price_str = f"${est_price:.2f}" if est_price is not None else "unavailable"
            charge_str = f"${max_charge:.2f}" if max_charge is not None else "unavailable"
            console.print(
                f"\n[bold]Cost estimate for this job:[/bold]\n"
                f"  Estimated price: [green]{price_str}[/green]\n"
                f"  Maximum charge:  [yellow]{charge_str}[/yellow] "
                f"(worst-case cap)\n"
            )

        # If agreed_max_usd is less than the max_charge_usd the backend will
        # reject it — give the user a chance to update before submitting.
        if max_charge is not None and agreed_max_usd < max_charge:
            if not json_output:
                console.print(
                    f"[yellow]Note:[/yellow] Your --agreed-max-usd ({agreed_max_usd:.2f}) "
                    f"is below the server max-charge cap (${max_charge:.2f}). "
                    f"The backend may reject the submission."
                )

        estimate_ok = True
    except Exception as est_exc:
        if not json_output:
            err_console.print(
                f"[yellow]Warning:[/yellow] Could not fetch estimate: {est_exc}"
            )
        # Fall through: still allow submit after explicit confirmation below

    # Require confirmation unless --yes or --json (scripted use)
    if not yes and not json_output:
        if estimate_ok:
            confirmed = typer.confirm("Proceed with submission?")
        else:
            confirmed = typer.confirm(
                f"Estimate unavailable. Submit with agreed-max-usd=${agreed_max_usd:.2f}?"
            )
        if not confirmed:
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit()

    payload: dict = {
        "model_slug": model_slug,
        "model_name": model_name,
        "tune_type": tune_type,
        "epochs": epochs,
        "dataset_size_mb": dataset_size_mb,
        "agreed_max_usd": agreed_max_usd,
        "scheduling_mode": scheduling_mode,
    }
    if task_type:
        payload["task_type"] = task_type
    # Build hyperparams sub-dict as expected by SubmitJobRequest (schemas.py:205)
    hyperparams: dict = {}
    if learning_rate is not None:
        hyperparams["learning_rate"] = learning_rate
    if lora_rank is not None:
        hyperparams["lora_rank"] = lora_rank
    if warmup_ratio is not None:
        hyperparams["warmup_ratio"] = warmup_ratio
    if hyperparams:
        payload["hyperparams"] = hyperparams

    with console.status("[bold]Submitting job..."):
        result = client.submit_job(payload)

    job_id = result.get("job_id", result.get("id", ""))
    upload_url = result.get("upload_url")

    if not job_id:
        err_console.print(
            "[red]Error:[/red] Server did not return a job_id. Response:\n"
            + json.dumps(result, indent=2)
        )
        raise typer.Exit(code=1)

    if not json_output:
        console.print(f"[green]Job created:[/green] [bold]{job_id}[/bold]")

    if upload_url:
        with console.status(f"[bold]Uploading dataset ({dataset_size_mb:.2f} MB)..."):
            client.upload_dataset(upload_url, dataset)
        if not json_output:
            console.print("[green]Dataset uploaded.[/green]")
    else:
        if not json_output:
            console.print("[dim]No upload_url in response — dataset upload skipped.[/dim]")

    if json_output:
        console.print_json(json.dumps(result))
    else:
        console.print(
            f"\n[bold]Next step:[/bold] "
            f"[cyan]yachay jobs status {job_id} --watch[/cyan]"
        )


# --------------------------------------------------------------------------
# List
# --------------------------------------------------------------------------

def cmd_jobs_list(
    client: CLIApiClient,
    status: Optional[str] = None,
    limit: int = 20,
    cursor: Optional[str] = None,
    json_output: bool = False,
) -> None:
    """List fine-tuning jobs."""
    result = client.list_jobs(status=status, limit=limit, cursor=cursor)

    jobs = result.get("jobs", result.get("data", []))
    next_cursor = result.get("next_cursor")

    if json_output:
        console.print_json(json.dumps(result))
        return

    if not jobs:
        console.print("[dim]No jobs found.[/dim]")
        return

    table = Table(title="Fine-Tuning Jobs")
    table.add_column("Job ID", style="cyan")
    table.add_column("Model")
    table.add_column("Status")
    table.add_column("Tune Type")
    table.add_column("Created")

    for job in jobs:
        table.add_row(
            job.get("job_id", job.get("id", "—")),
            job.get("model_slug", job.get("model", "—")),
            _status_color(job.get("status", "—")),
            job.get("tune_type", "—"),
            job.get("created_at", job.get("created", "—")),
        )

    console.print(table)

    if next_cursor:
        console.print(f"\n[dim]More results available. Use --cursor {next_cursor}[/dim]")


# --------------------------------------------------------------------------
# Status + Watch
# --------------------------------------------------------------------------

def cmd_jobs_status(
    client: CLIApiClient,
    job_id: str,
    watch: bool = False,
    timeout_minutes: int = 240,
    json_output: bool = False,
) -> None:
    """Show the status of a fine-tuning job.

    Use --watch to poll until the job reaches a terminal state.
    Press Ctrl-C to stop watching.
    """
    if not watch:
        job = client.get_job(job_id)
        if json_output:
            console.print_json(json.dumps(job))
        else:
            _print_job_panel(job)
        return

    # F5: watching mode with hard deadline to prevent infinite hang
    deadline = time.monotonic() + timeout_minutes * 60
    if not json_output:
        console.print(
            f"[dim]Watching job [bold]{job_id}[/bold] "
            f"(timeout {timeout_minutes}m) — press Ctrl-C to stop[/dim]\n"
        )

    try:
        while True:
            if time.monotonic() >= deadline:
                err_console.print(
                    f"[yellow]Watch timeout:[/yellow] Job {job_id} has not reached a "
                    f"terminal state after {timeout_minutes} minutes. "
                    "Run `yachay jobs status` later to check."
                )
                raise typer.Exit(code=1)

            try:
                job = client.get_job(job_id)
            except _httpx.RequestError as net_exc:
                err_console.print(
                    f"[yellow]Network error (retrying):[/yellow] {net_exc}"
                )
                time.sleep(_POLL_INTERVAL)
                continue

            status = job.get("status") or "—"
            if json_output:
                # In JSON mode, emit the current state to stdout on each poll
                import sys as _sys
                _sys.stdout.write(json.dumps(job) + "\n")
                _sys.stdout.flush()
            else:
                _print_job_panel(job)

            if status in _TERMINAL_STATUSES:
                if not json_output:
                    if status == "completed":
                        console.print(
                            f"\n[green]Job complete.[/green] Download with: "
                            f"[cyan]yachay jobs download {job_id}[/cyan]"
                        )
                    else:
                        console.print(f"\n[red]Job ended with status:[/red] {status}")
                # Exit non-zero for failed/cancelled
                if status != "completed":
                    raise typer.Exit(code=1)
                break

            time.sleep(_POLL_INTERVAL)
    except KeyboardInterrupt:
        if not json_output:
            console.print("\n[dim]Stopped watching.[/dim]")


def _print_job_panel(job: dict) -> None:
    status = job.get("status") or "—"
    job_id = job.get("job_id", job.get("id", "—"))
    model = job.get("model_slug", job.get("model", "—"))
    tune_type = job.get("tune_type", "—")
    progress_pct = job.get("progress_pct")
    queue_pos = job.get("queue_position")
    est_wait = job.get("estimated_wait_seconds")
    created = job.get("created_at", job.get("created", "—"))
    error_msg = job.get("error_message", job.get("error"))

    lines = [
        f"[bold]Job ID:[/bold]    {job_id}",
        f"[bold]Model:[/bold]     {model}",
        f"[bold]Tune type:[/bold] {tune_type}",
        f"[bold]Status:[/bold]    {_status_color(status)}",
        f"[bold]Created:[/bold]   {created}",
    ]

    if progress_pct is not None:
        lines.append(f"[bold]Progress:[/bold]  {progress_pct:.1f}%")
    if queue_pos is not None:
        wait_str = f" (~{est_wait}s wait)" if est_wait else ""
        lines.append(f"[bold]Queue pos:[/bold] #{queue_pos}{wait_str}")
    if error_msg:
        lines.append(f"[bold red]Error:[/bold red]     {error_msg}")

    panel_content = "\n".join(lines)
    console.print(Panel(panel_content, title="Job Status", expand=False))


def _status_color(status: str) -> str:
    mapping = {
        "queued": "[yellow]queued[/yellow]",
        "running": "[blue]running[/blue]",
        "completed": "[green]completed[/green]",
        "failed": "[red]failed[/red]",
        "cancelled": "[dim]cancelled[/dim]",
    }
    return mapping.get(status.lower() if status else "", status)


# --------------------------------------------------------------------------
# Download
# --------------------------------------------------------------------------

def cmd_jobs_download(
    client: CLIApiClient,
    job_id: str,
    output_dir: Optional[Path] = None,
    json_output: bool = False,
) -> None:
    """Download adapter files for a completed job."""
    with console.status("[bold]Fetching download URLs..."):
        urls = client.download_job(job_id)

    if json_output:
        console.print_json(json.dumps(urls))
        return

    if output_dir is None:
        # Sanitize server-controlled job_id to strip any directory traversal
        # components before joining to cwd (M2 fix).
        safe_id = Path(job_id).name or "job_download"
        output_dir = Path.cwd() / safe_id
    else:
        output_dir = output_dir.expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    files_to_download = [
        ("adapter_url", "adapter_model.safetensors"),
        ("readme_url", "README.md"),
        ("license_url", "LICENSE"),
    ]

    downloaded = []
    for key, filename in files_to_download:
        url = urls.get(key)
        if not url:
            continue
        dest = output_dir / filename
        with console.status(f"[bold]Downloading {filename}..."):
            # F6: stream the response in chunks to avoid buffering multi-GB
            # adapters in memory.  Use stream=False workaround via iter_bytes.
            try:
                with _httpx.stream("GET", url, timeout=300.0) as r:
                    if r.status_code == 200:
                        with dest.open("wb") as fh:
                            for chunk in r.iter_bytes(chunk_size=8 * 1024 * 1024):
                                fh.write(chunk)
                        downloaded.append(str(dest))
                        console.print(f"[green]Saved:[/green] {dest}")
                    else:
                        err_console.print(
                            f"[yellow]Warning:[/yellow] Failed to download {filename} "
                            f"(HTTP {r.status_code})"
                        )
            except Exception as dl_exc:
                err_console.print(
                    f"[yellow]Warning:[/yellow] Error downloading {filename}: {dl_exc}"
                )

    if downloaded:
        console.print(f"\n[bold]Files saved to:[/bold] {output_dir}")
    else:
        err_console.print("[yellow]No files were downloaded.[/yellow]")
        raise typer.Exit(code=1)
