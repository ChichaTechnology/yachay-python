"""
yachay account me / prefs / export commands.
"""

from __future__ import annotations

import json
import webbrowser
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
# me — account summary
# --------------------------------------------------------------------------

def cmd_account_me(
    client: CLIApiClient,
    json_output: bool = False,
) -> None:
    """Show your Yachay account summary.

    Calls GET /me. Requires Firebase login session.
    """
    result = client.account_me()

    if json_output:
        console.print_json(json.dumps(result))
        return

    pm_brand = result.get("payment_method_brand") or ""
    pm_last4 = result.get("payment_method_last4") or ""
    pm_on_file = result.get("payment_method_on_file", False)
    exp_m = result.get("payment_method_exp_month")
    exp_y = result.get("payment_method_exp_year")

    if pm_on_file and pm_brand:
        card_str = f"{pm_brand.capitalize()} •••• {pm_last4}"
        if exp_m and exp_y:
            card_str += f" (exp {exp_m:02d}/{exp_y})"
    elif pm_on_file:
        card_str = f"•••• {pm_last4}" if pm_last4 else "[green]on file[/green]"
    else:
        card_str = "[yellow]none — run yachay setup-card[/yellow]"

    free_credit = result.get("free_credit_remaining_usd")
    credit_str = f"${free_credit:.2f}" if free_credit is not None else "—"

    pause_str = ""
    if result.get("submits_paused"):
        reason = result.get("submit_pause_reason") or "unknown"
        pause_str = f"\n[bold red]Submits paused:[/bold red] {reason}"

    prefs = result.get("notification_prefs") or {}

    table = Table(title="Account Summary", show_header=False)
    table.add_column("Key", style="dim")
    table.add_column("Value")
    table.add_row("UID", result.get("uid", "—"))
    table.add_row("Email", result.get("email") or "—")
    table.add_row("Display name", result.get("display_name") or "—")
    table.add_row("Tier", result.get("tier", "—"))
    table.add_row("Per-job cap", f"${result.get('per_job_cap_usd', 0):.0f}")
    table.add_row("Card on file", card_str)
    table.add_row("Free credit", credit_str)
    table.add_row("High-cap approved", "[green]yes[/green]" if result.get("high_cap_approved") else "no")
    table.add_row("Job completion email", "[green]on[/green]" if prefs.get("job_completion_email") else "off")
    table.add_row("Weekly billing email", "[green]on[/green]" if prefs.get("weekly_billing_email") else "off")
    table.add_row("Product updates email", "[green]on[/green]" if prefs.get("product_updates_email") else "off")
    table.add_row("Account portal", result.get("account_portal_url", "—"))

    console.print(table)
    if pause_str:
        console.print(pause_str)


# --------------------------------------------------------------------------
# prefs — get/set notification preferences
# --------------------------------------------------------------------------

def cmd_account_prefs(
    client: CLIApiClient,
    job_completion_email: Optional[bool] = None,
    weekly_billing_email: Optional[bool] = None,
    product_updates_email: Optional[bool] = None,
    json_output: bool = False,
) -> None:
    """Get or update notification preferences.

    With no flags: display current preferences (via GET /me).
    With flags: PATCH /me/preferences with only the supplied values.

    Example:
        yachay account prefs --job-completion-email true
        yachay account prefs --weekly-billing-email false
    """
    patch: dict = {}
    if job_completion_email is not None:
        patch["job_completion_email"] = job_completion_email
    if weekly_billing_email is not None:
        patch["weekly_billing_email"] = weekly_billing_email
    if product_updates_email is not None:
        patch["product_updates_email"] = product_updates_email

    if patch:
        with console.status("[bold]Updating preferences..."):
            result = client.account_update_prefs(patch)
    else:
        # Read-only: just show current state
        with console.status("[bold]Fetching preferences..."):
            result = client.account_me()

    if json_output:
        prefs = result.get("notification_prefs", result)
        console.print_json(json.dumps(prefs))
        return

    prefs = result.get("notification_prefs") or {}
    table = Table(title="Notification Preferences", show_header=False)
    table.add_column("Preference", style="dim")
    table.add_column("Value")
    table.add_row(
        "Job completion email",
        "[green]on[/green]" if prefs.get("job_completion_email") else "off",
    )
    table.add_row(
        "Weekly billing email",
        "[green]on[/green]" if prefs.get("weekly_billing_email") else "off",
    )
    table.add_row(
        "Product updates email",
        "[green]on[/green]" if prefs.get("product_updates_email") else "off",
    )
    console.print(table)

    if patch:
        console.print("[green]Preferences updated.[/green]")


# --------------------------------------------------------------------------
# export — GDPR data export
# --------------------------------------------------------------------------

def cmd_account_export(
    client: CLIApiClient,
    output: Optional[Path] = None,
    json_output: bool = False,
) -> None:
    """Download your GDPR Article 20 data export from Yachay.

    Calls GET /me/export. Returns jobs, notification preferences, billing
    snapshots, and a link to the umbrella identity export.

    Pass --output <file.json> to save the export to disk.
    """
    with console.status("[bold]Fetching data export..."):
        result = client.account_export()

    if output:
        output = output.expanduser()

    if json_output:
        # --json takes precedence: emit JSON to stdout.  If --output is also
        # given, write the file AND emit a JSON status blob to stdout so
        # machine consumers can detect success.
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2), encoding="utf-8")
            console.print_json(json.dumps({"saved": str(output), "ok": True}))
        else:
            console.print_json(json.dumps(result))
        return

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        console.print(f"[green]Export saved:[/green] [bold]{output}[/bold]")
        truncated = result.get("truncated", False)
        if truncated:
            console.print(
                "[yellow]Warning:[/yellow] Export was truncated (>10,000 jobs). "
                "Contact support@yachaymodels.com for the full set."
            )
        return

    jobs = result.get("jobs", [])
    truncated = result.get("truncated", False)
    exported_at = result.get("exported_at", "—")
    umbrella_url = result.get("umbrella_export_url", "")

    table = Table(title="Data Export Summary", show_header=False)
    table.add_column("Field", style="dim")
    table.add_column("Value")
    table.add_row("UID", result.get("uid", "—"))
    table.add_row("Exported at", exported_at)
    table.add_row("Jobs included", str(len(jobs)) + (" (truncated)" if truncated else ""))
    table.add_row("Umbrella export", umbrella_url)

    console.print(table)
    console.print(
        "\n[dim]Pass --output <file.json> to save the full export to disk.[/dim]"
    )
