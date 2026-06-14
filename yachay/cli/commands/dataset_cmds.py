"""
yachay datasets generate / commit commands.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ..api import CLIApiClient

console = Console()
err_console = Console(stderr=True)


# --------------------------------------------------------------------------
# generate — Easy Mode AI dataset generation
# --------------------------------------------------------------------------

def cmd_datasets_generate(
    client: CLIApiClient,
    task_type: str,
    source_material: str,
    num_examples: int = 20,
    model_label: Optional[str] = None,
    json_output: bool = False,
) -> None:
    """Generate a fine-tuning dataset from source material via AI (Easy Mode).

    Calls POST /dataset/generate. The server generates examples server-side
    and returns a preview sample plus a generation_id. Use
    ``yachay datasets commit <generation_id>`` to retrieve the full set.
    """
    payload: dict = {
        "task_type": task_type,
        "source_material": source_material,
        "num_examples": num_examples,
    }
    if model_label:
        payload["model_label"] = model_label

    with console.status("[bold]Generating dataset via AI..."):
        result = client.dataset_generate(payload)

    if json_output:
        console.print_json(json.dumps(result))
        return

    gen_id = result.get("generation_id", "—")
    total = result.get("total", 0)
    daily_remaining = result.get("daily_remaining")
    sample = result.get("sample", [])

    console.print(
        Panel(
            f"[bold]Generation ID:[/bold] [cyan]{gen_id}[/cyan]\n"
            f"[bold]Total examples:[/bold] {total}\n"
            f"[bold]Daily remaining:[/bold] {daily_remaining if daily_remaining is not None else '—'}\n"
            f"[bold]Task type:[/bold] {task_type}",
            title="Dataset Generated",
            expand=False,
        )
    )

    if sample:
        console.print(f"\n[bold]Sample ({min(3, len(sample))} of {total}):[/bold]")
        for i, ex in enumerate(sample[:3], 1):
            console.print(f"  [dim]{i}.[/dim] {json.dumps(ex)[:120]}{'…' if len(json.dumps(ex)) > 120 else ''}")

    console.print(
        f"\n[bold]Next step:[/bold] [cyan]yachay datasets commit {gen_id}[/cyan]"
    )


# --------------------------------------------------------------------------
# commit — retrieve full generated dataset
# --------------------------------------------------------------------------

def cmd_datasets_commit(
    client: CLIApiClient,
    generation_id: str,
    output: Optional[Path] = None,
    json_output: bool = False,
) -> None:
    """Commit a generated dataset and download the full example set.

    Calls POST /dataset/{generation_id}/commit. The full set is returned
    exactly once (idempotent on double-click). Optionally saves to a file.
    """
    with console.status("[bold]Fetching full dataset..."):
        result = client.dataset_commit(generation_id)

    if json_output:
        console.print_json(json.dumps(result))
        return

    examples = result.get("examples", [])
    task_type = result.get("task_type", "—")
    total = result.get("total", len(examples))

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")
        console.print(
            f"[green]Saved {total} examples[/green] ({task_type}) → [bold]{output}[/bold]"
        )
    else:
        console.print(
            Panel(
                f"[bold]Task type:[/bold] {task_type}\n"
                f"[bold]Total examples:[/bold] {total}",
                title="Dataset Committed",
                expand=False,
            )
        )
        console.print(f"\n[dim]Pass --output <file.jsonl> to save to disk.[/dim]")
        for i, ex in enumerate(examples[:5], 1):
            console.print(f"  [dim]{i}.[/dim] {json.dumps(ex)[:120]}")
        if total > 5:
            console.print(f"  [dim]… {total - 5} more[/dim]")


# --------------------------------------------------------------------------
# upload — BYO dataset: get signed URL from backend, then PUT directly to GCS
# --------------------------------------------------------------------------

def cmd_datasets_upload(
    client: CLIApiClient,
    file_path: Path,
    model_slug: str,
    model_name: str,
    agreed_max_usd: float,
    tune_type: str = "lora",
    epochs: int = 3,
    scheduling_mode: str = "flex_start",
    task_type: Optional[str] = None,
    yes: bool = False,
    json_output: bool = False,
) -> None:
    """Upload a local JSONL dataset (BYO) via a signed GCS URL.

    1. Validates the local file exists and is readable.
    2. Fetches a cost estimate and prompts for confirmation.
    3. Submits a job via POST /jobs to get a signed upload URL.
    4. PUTs the file directly to the signed GCS URL (no Authorization header —
       the URL is pre-authorized by GCS signed-URL credentials).

    This is equivalent to ``yachay jobs submit`` but makes the upload step
    explicit and can be used to inspect the job before the upload starts.
    """
    file_path = file_path.expanduser()
    if not file_path.exists():
        err_console.print(f"[red]Error:[/red] File not found: {file_path}")
        raise typer.Exit(code=2)

    if not file_path.is_file():
        err_console.print(f"[red]Error:[/red] Path is not a file: {file_path}")
        raise typer.Exit(code=2)

    try:
        file_path.open("rb").close()
    except PermissionError:
        err_console.print(f"[red]Error:[/red] Cannot read file: {file_path}")
        raise typer.Exit(code=2)

    dataset_size_mb = round(file_path.stat().st_size / (1024 * 1024), 4)

    # B1b: fetch estimate and confirm before uploading (mirrors B1 in job_cmds.py)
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
                f"\n[bold]Cost estimate for this upload:[/bold]\n"
                f"  Estimated price: [green]{price_str}[/green]\n"
                f"  Maximum charge:  [yellow]{charge_str}[/yellow] "
                f"(worst-case cap)\n"
            )
        estimate_ok = True
    except Exception as est_exc:
        if not json_output:
            err_console.print(
                f"[yellow]Warning:[/yellow] Could not fetch estimate: {est_exc}"
            )

    if not yes and not json_output:
        if estimate_ok:
            confirmed = typer.confirm("Proceed with upload and submission?")
        else:
            confirmed = typer.confirm(
                f"Estimate unavailable. Upload with agreed-max-usd=${agreed_max_usd:.2f}?"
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

    with console.status("[bold]Requesting signed upload URL..."):
        resp = client.dataset_upload_request(payload)

    job_id = resp.get("job_id", "")
    upload_url = resp.get("upload_url")

    if not job_id:
        err_console.print(
            "[red]Error:[/red] Server did not return a job_id.\n"
            + json.dumps(resp, indent=2)
        )
        raise typer.Exit(code=1)

    if not upload_url:
        err_console.print("[red]Error:[/red] Server did not return an upload URL.")
        raise typer.Exit(code=1)

    if not json_output:
        console.print(f"[green]Job created:[/green] [bold]{job_id}[/bold]")

    with console.status(f"[bold]Uploading {dataset_size_mb:.2f} MB to GCS (no auth header)..."):
        client.upload_dataset_signed(upload_url, file_path)

    if not json_output:
        console.print("[green]Upload complete.[/green]")

    if json_output:
        console.print_json(json.dumps(resp))
    else:
        console.print(
            f"\n[bold]Next step:[/bold] [cyan]yachay jobs status {job_id} --watch[/cyan]"
        )
