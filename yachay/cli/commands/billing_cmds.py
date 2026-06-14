"""
yachay billing command.
"""

from __future__ import annotations

import json

from rich.console import Console
from rich.table import Table

from ..api import CLIApiClient

console = Console()


def cmd_billing(
    client: CLIApiClient,
    json_output: bool = False,
) -> None:
    """Show your billing summary."""
    summary = client.billing_summary()

    if json_output:
        console.print_json(json.dumps(summary))
        return

    # F1: render using the REAL BillingSummaryResponse fields:
    #   total_spend_usd, estimated_in_flight_usd, storage_extensions_usd,
    #   counts (dict), counts_truncated, billing_portal_url
    table = Table(title="Billing Summary", show_header=False)
    table.add_column("Field", style="dim")
    table.add_column("Value")

    total = summary.get("total_spend_usd")
    in_flight = summary.get("estimated_in_flight_usd")
    storage_ext = summary.get("storage_extensions_usd")
    counts = summary.get("counts") or {}
    counts_truncated = summary.get("counts_truncated", False)
    portal_url = summary.get("billing_portal_url", "")

    if total is not None:
        table.add_row("Total spend", f"${total:.2f}")
    if in_flight is not None:
        table.add_row("In-flight (est.)", f"${in_flight:.2f}")
    if storage_ext is not None:
        table.add_row("Storage extensions", f"${storage_ext:.2f}")

    # Show job counts per status
    if counts:
        for status_key, count in counts.items():
            label = f"Jobs ({status_key})"
            count_str = str(count) + (" (truncated)" if counts_truncated else "")
            table.add_row(label, count_str)
    elif counts_truncated:
        table.add_row("Jobs", "1000+ (truncated)")

    if portal_url:
        table.add_row("Billing portal", portal_url)

    if table.row_count == 0:
        # Fallback: surface whatever came back as raw JSON rows
        for k, v in summary.items():
            table.add_row(k, str(v))

    console.print(table)

    if counts_truncated:
        console.print(
            "[dim]Note: counts are approximate — your account has more jobs "
            "than the display cap.[/dim]"
        )

    if portal_url:
        console.print(
            f"\n[dim]Manage payment method:[/dim] [cyan]{portal_url}[/cyan]"
        )
