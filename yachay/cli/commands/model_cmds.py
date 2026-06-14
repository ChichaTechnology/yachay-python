"""
yachay models list command.
"""

from __future__ import annotations

import json
from typing import Optional

from rich.console import Console
from rich.table import Table

from ..api import CLIApiClient

console = Console()
err_console = Console(stderr=True)


def cmd_models_list(
    client: Optional[CLIApiClient],
    json_output: bool = False,
) -> None:
    """List available models.

    F3: GET /v1/models is a PUBLIC endpoint — no auth required.
    If a client is provided (user is logged in) it is used; otherwise a
    lightweight anonymous client is created so `yachay models list` works
    without `yachay login`.
    """
    from ..api import CLIApiClient as _CLIApiClient
    from ..config import get_api_url as _get_api_url

    _client = client
    _owned = False
    if _client is None:
        # F3: anonymous client — no auth header needed for the public endpoint
        _client = _CLIApiClient(
            auth_header="",
            api_url=_get_api_url(),
        )
        _owned = True

    try:
        models = _client.models_list()
    finally:
        if _owned:
            _client.close()

    if json_output:
        console.print_json(json.dumps(models))
        return

    if not models:
        console.print("[dim]No models found.[/dim]")
        return

    table = Table(title="Available Models")
    # F3: ModelEntry.slug is the correct field name (verified in schemas.py)
    table.add_column("Slug", style="bold cyan")
    table.add_column("Name")
    table.add_column("Parameters (B)")
    table.add_column("Typical Cost")

    for m in models:
        if isinstance(m, str):
            table.add_row(m, "", "", "")
        else:
            # Prefer 'slug'; fall back to legacy 'id'/'model_id' for old API compat
            slug = m.get("slug", m.get("id", m.get("model_id", "—")))
            name = m.get("display_name", m.get("name", ""))
            params = str(m.get("parameters_b", "")) if m.get("parameters_b") is not None else ""
            cost = f"${m['typical_tune_cost_usd']:.2f}" if m.get("typical_tune_cost_usd") is not None else ""
            table.add_row(slug, name, params, cost)

    console.print(table)
