"""
Yachay CLI entry point.

Usage:
    yachay [--api-key KEY] [--api-url URL] [--json] <command> [args]

Run `yachay --help` for the full command surface.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import httpx
import typer
from rich.console import Console

import yachay as _yachay_pkg
from .._exceptions import APIError, AuthError, RateLimitError
from .api import CLIApiClient
from .auth import SessionExpiredError, resolve_auth
from .config import get_api_url
from .commands.account_cmds import cmd_account_export, cmd_account_me, cmd_account_prefs
from .commands.auth_cmds import cmd_auth_status, cmd_login, cmd_logout
from .commands.billing_cmds import cmd_billing
from .commands.chat_cmds import cmd_chat
from .commands.dataset_cmds import cmd_datasets_commit, cmd_datasets_generate, cmd_datasets_upload
from .commands.endpoints_cmds import (
    cmd_endpoints_create_api_key,
    cmd_endpoints_deploy,
    cmd_endpoints_list,
    cmd_endpoints_status,
    cmd_endpoints_undeploy,
)
from .commands.infer_cmds import cmd_infer_playground
from .commands.job_cmds import (
    cmd_jobs_download,
    cmd_jobs_list,
    cmd_jobs_status,
    cmd_jobs_submit,
)
from .commands.jobs_extended_cmds import (
    cmd_jobs_cancel,
    cmd_jobs_estimate,
    cmd_jobs_extend_storage,
    cmd_jobs_metrics,
)
from .commands.model_cmds import cmd_models_list

# ---------------------------------------------------------------------------
# Typer app tree
# ---------------------------------------------------------------------------

app = typer.Typer(
    name="yachay",
    help="Yachay developer CLI — fine-tune and run Condor Models.",
    no_args_is_help=True,
    invoke_without_command=True,
    rich_markup_mode="rich",
)

auth_app = typer.Typer(help="Authentication commands.")
models_app = typer.Typer(help="Model catalog commands.")
jobs_app = typer.Typer(help="Fine-tuning job commands.")
datasets_app = typer.Typer(help="Dataset generation and upload commands.")
infer_app = typer.Typer(help="Inference playground commands.")
endpoints_app = typer.Typer(help="Hosted inference endpoint commands.")
account_app = typer.Typer(help="Account management commands.")

app.add_typer(auth_app, name="auth")
app.add_typer(models_app, name="models")
app.add_typer(jobs_app, name="jobs")
app.add_typer(datasets_app, name="datasets")
app.add_typer(infer_app, name="infer")
app.add_typer(endpoints_app, name="endpoints")
app.add_typer(account_app, name="account")

console = Console()
err_console = Console(stderr=True)

# ---------------------------------------------------------------------------
# Global state (populated via callback)
# ---------------------------------------------------------------------------

class _GlobalState:
    api_key: Optional[str] = None
    api_url: Optional[str] = None
    json_output: bool = False


_state = _GlobalState()


@app.callback()
def global_options(
    ctx: typer.Context,
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="YACHAY_API_KEY",
        help="Yachay API key (yck_...) or Firebase id_token. Overrides stored session.",
        show_default=False,
    ),
    api_url: Optional[str] = typer.Option(
        None,
        "--api-url",
        envvar="YACHAY_API_BASE",
        help=(
            "Override the Yachay API base URL (include /v1, e.g. "
            "https://staging-api.yachaymodels.com/v1). "
            "Also reads YACHAY_API_BASE env var. "
            "Does NOT affect auth/federation endpoints (condorbox.ai)."
        ),
        show_default=False,
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Output results as JSON.",
    ),
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show version and exit.",
        is_eager=True,
    ),
) -> None:
    if version:
        if json_output:
            console.print_json(json.dumps({"version": _yachay_pkg.__version__}))
        else:
            console.print(f"yachay {_yachay_pkg.__version__}")
        raise typer.Exit()

    _state.api_key = api_key
    _state.api_url = api_url or get_api_url()
    _state.json_output = json_output


# ---------------------------------------------------------------------------
# Helper: build an authenticated CLIApiClient
# ---------------------------------------------------------------------------

def _handle_auth_exit(message: str, error_type: str) -> None:
    """Print an auth error and exit 1, honouring --json mode."""
    if _state.json_output:
        err_console.print_json(json.dumps({"error": message, "type": error_type}))
    else:
        err_console.print(f"[red]{error_type}:[/red] {message}")
    raise typer.Exit(code=1)


def _get_client() -> CLIApiClient:
    """Resolve auth and return a CLIApiClient. Exits on auth failure."""
    try:
        auth_header, auth_type = resolve_auth(explicit_api_key=_state.api_key)
    except SessionExpiredError as exc:
        _handle_auth_exit(str(exc), "SessionExpiredError")
        raise typer.Exit(code=1)  # defensive: _handle_auth_exit always raises, but
        # this keeps auth_header/auth_type provably bound below (and satisfies type checkers)
    except RuntimeError as exc:
        _handle_auth_exit(str(exc), "RuntimeError")
        raise typer.Exit(code=1)

    # Stash the auth type so _handle_api_error can give a helpful hint
    # when an API-key credential hits a Firebase-only endpoint (401).
    _state._auth_type = auth_type

    return CLIApiClient(
        auth_header=auth_header,
        api_url=_state.api_url or get_api_url(),
        auth_mode=auth_type,
    )


def _handle_api_error(exc: Exception) -> None:
    """Print a rich-formatted error for expected API exceptions and exit 1."""
    if _state.json_output:
        # Item 24: in --json mode, emit a machine-readable JSON envelope to stderr
        exc_type = type(exc).__name__
        err_console.print_json(json.dumps({"error": str(exc), "type": exc_type}))
        raise typer.Exit(code=1)

    if isinstance(exc, AuthError):
        auth_type = getattr(_state, "_auth_type", None)
        hint = ""
        if auth_type == "api-key":
            hint = (
                "\n[dim]This command requires an interactive login. "
                "Run [cyan]yachay login[/cyan] to sign in.[/dim]"
            )
        err_console.print(f"[red]Authentication error:[/red] {exc}{hint}")
    elif isinstance(exc, RateLimitError):
        err_console.print(f"[yellow]Rate limit:[/yellow] {exc}")
    elif isinstance(exc, APIError):
        # B6: detect STALE_ESTIMATE error code and surface a targeted message
        body = getattr(exc, "body", "") or ""
        try:
            import json as _json
            err_data = _json.loads(body)
            err_code = (
                err_data.get("error", {}).get("code")
                if isinstance(err_data.get("error"), dict)
                else None
            )
        except Exception:
            err_code = None
        if err_code == "STALE_ESTIMATE":
            err_console.print(
                "[red]Price changed:[/red] The estimate has expired or the price has changed "
                "since your estimate. Run [cyan]yachay jobs estimate[/cyan] to get a fresh "
                "estimate and resubmit with the updated [bold]--agreed-max-usd[/bold]."
            )
        elif getattr(exc, "status", None) == 404:
            # N5: feature-gated endpoints return 404 when the flag is off
            err_console.print(f"[red]Not found (HTTP 404):[/red] {exc}")
            err_console.print(
                "[dim]If you're using a feature like dataset generation or inference, "
                "it may not be enabled on your account or in your region yet. "
                "Contact support@yachaymodels.com if you believe this is an error.[/dim]"
            )
        else:
            err_console.print(f"[red]API error:[/red] {exc}")
    else:
        err_console.print(f"[red]Error:[/red] {exc}")
    raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# auth sub-commands
# ---------------------------------------------------------------------------

@auth_app.command("login")
def auth_login() -> None:
    """Sign in via condorbox.ai and store credentials."""
    try:
        cmd_login()
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_api_error(exc)


@auth_app.command("logout")
def auth_logout() -> None:
    """Sign out and revoke the stored session."""
    try:
        cmd_logout()
    except Exception as exc:
        _handle_api_error(exc)


@auth_app.command("status")
def auth_status() -> None:
    """Show current authentication status."""
    cmd_auth_status(
        json_output=_state.json_output,
        explicit_api_key=_state.api_key,
    )


@app.command("version")
def version_cmd() -> None:
    """Print the yachay package version and exit."""
    if _state.json_output:
        console.print_json(json.dumps({"version": _yachay_pkg.__version__}))
    else:
        console.print(f"yachay {_yachay_pkg.__version__}")


# Alias: `yachay whoami`
@app.command("whoami")
def whoami() -> None:
    """Show who you are currently signed in as (alias for `yachay auth status`)."""
    cmd_auth_status(
        json_output=_state.json_output,
        explicit_api_key=_state.api_key,
    )


# Alias: `yachay login` (convenience — no need to type `auth login`)
@app.command("login")
def login() -> None:
    """Sign in via condorbox.ai (alias for `yachay auth login`)."""
    try:
        cmd_login()
    except typer.Exit:
        raise
    except Exception as exc:
        _handle_api_error(exc)


@app.command("logout")
def logout() -> None:
    """Sign out (alias for `yachay auth logout`)."""
    try:
        cmd_logout()
    except Exception as exc:
        _handle_api_error(exc)


# ---------------------------------------------------------------------------
# models sub-commands
# ---------------------------------------------------------------------------

@models_app.command("list")
def models_list() -> None:
    """List available models (no login required — public endpoint)."""
    # F3: GET /v1/models is public — no credentials are required.
    # Attempt to resolve auth so that logged-in users get an authenticated client,
    # but silently fall back to None (anonymous) if no credentials are available.
    # We call resolve_auth directly (rather than _get_client) to avoid printing
    # an "Not authenticated" error message when the user is simply not logged in.
    client = None
    try:
        auth_header, auth_mode = resolve_auth(explicit_api_key=_state.api_key)
        client = CLIApiClient(
            auth_header=auth_header,
            api_url=_state.api_url or get_api_url(),
            auth_mode=auth_mode,
        )
    except (SessionExpiredError, RuntimeError):
        # No credentials available — proceed anonymously.
        # cmd_models_list creates an unauthenticated CLIApiClient for the
        # public /v1/models endpoint when client is None.
        client = None
    try:
        cmd_models_list(client, json_output=_state.json_output)
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    except httpx.RequestError as exc:
        # Network failure during the /v1/models call (anonymous or authenticated).
        # Surface a clean message instead of an uncaught traceback.
        err_console.print(f"[red]Network error:[/red] Could not reach the Yachay API. {exc}")
        raise typer.Exit(code=1)
    finally:
        if client is not None:
            client.close()


# ---------------------------------------------------------------------------
# jobs sub-commands
# ---------------------------------------------------------------------------

@jobs_app.command("submit")
def jobs_submit(
    model_slug: str = typer.Option(..., "--model", help="Base model slug to fine-tune."),
    model_name: str = typer.Option(..., "--model-name", help="Name for your fine-tuned model."),
    dataset: Path = typer.Option(..., "--dataset", help="Path to the JSONL training dataset."),
    agreed_max_usd: float = typer.Option(
        ...,
        "--agreed-max-usd",
        help="Maximum cost you agree to pay (USD). Shown alongside the estimate for confirmation.",
    ),
    tune_type: str = typer.Option("lora", "--tune-type", help="Fine-tuning type (e.g. lora)."),
    epochs: int = typer.Option(3, "--epochs", help="Number of training epochs."),
    scheduling_mode: str = typer.Option(
        "flex_start",
        "--scheduling-mode",
        help="Scheduling mode: spot, flex_start (default), or on_demand.",
    ),
    task_type: Optional[str] = typer.Option(
        None, "--task-type", help="Task type (e.g. chat, completion)."
    ),
    learning_rate: Optional[float] = typer.Option(
        None, "--learning-rate", help="Learning rate override."
    ),
    lora_rank: Optional[int] = typer.Option(None, "--lora-rank", help="LoRA rank."),
    warmup_ratio: Optional[float] = typer.Option(
        None, "--warmup-ratio", help="Warmup ratio (0.0–0.2)."
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip confirmation prompt (for scripted/CI use)."
    ),
) -> None:
    """Submit a fine-tuning job.

    Fetches a cost estimate, displays it, and asks for confirmation before
    charging your card. Use --yes to bypass the prompt in CI/scripts.

    Example:
        yachay jobs submit \\
            --model llama-3.1-8b \\
            --model-name my-assistant \\
            --dataset train.jsonl \\
            --agreed-max-usd 10.00
    """
    client = _get_client()
    try:
        cmd_jobs_submit(
            client=client,
            model_slug=model_slug,
            dataset=dataset,
            agreed_max_usd=agreed_max_usd,
            model_name=model_name,
            tune_type=tune_type,
            epochs=epochs,
            scheduling_mode=scheduling_mode,
            task_type=task_type,
            learning_rate=learning_rate,
            lora_rank=lora_rank,
            warmup_ratio=warmup_ratio,
            yes=yes,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@jobs_app.command("list")
def jobs_list(
    status: Optional[str] = typer.Option(
        None, "--status", help="Filter by status (queued/running/completed/failed)."
    ),
    limit: int = typer.Option(20, "--limit", help="Max number of jobs to return."),
    cursor: Optional[str] = typer.Option(
        None, "--cursor", help="Pagination cursor from the previous list response."
    ),
) -> None:
    """List fine-tuning jobs."""
    client = _get_client()
    try:
        cmd_jobs_list(
            client=client,
            status=status,
            limit=limit,
            cursor=cursor,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@jobs_app.command("status")
def jobs_status(
    job_id: str = typer.Argument(..., help="Job ID."),
    watch: bool = typer.Option(
        False, "--watch", "-w", help="Poll until the job reaches a terminal state."
    ),
    timeout_minutes: int = typer.Option(
        240,
        "--timeout-minutes",
        help="Maximum watch duration in minutes (default 240). Exit non-zero if exceeded.",
    ),
) -> None:
    """Show the status of a fine-tuning job."""
    client = _get_client()
    try:
        cmd_jobs_status(
            client=client,
            job_id=job_id,
            watch=watch,
            timeout_minutes=timeout_minutes,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@jobs_app.command("download")
def jobs_download(
    job_id: str = typer.Argument(..., help="Job ID."),
    output_dir: Optional[Path] = typer.Option(
        None,
        "--output",
        "-o",
        help="Directory to save files into. Defaults to ./<job_id>/.",
    ),
) -> None:
    """Download adapter files for a completed job."""
    client = _get_client()
    try:
        cmd_jobs_download(
            client=client,
            job_id=job_id,
            output_dir=output_dir,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@jobs_app.command("estimate")
def jobs_estimate(
    model_slug: str = typer.Option(..., "--model", help="Base model slug."),
    dataset_size_mb: float = typer.Option(..., "--dataset-size-mb", help="Dataset file size in MB."),
    tune_type: str = typer.Option("lora", "--tune-type", help="Fine-tuning type (e.g. lora)."),
    epochs: int = typer.Option(3, "--epochs", help="Number of training epochs."),
    scheduling_mode: str = typer.Option(
        "flex_start",
        "--scheduling-mode",
        help="Scheduling mode: spot, flex_start (default), or on_demand.",
    ),
) -> None:
    """Estimate cost, queue position, and ETA before submitting a job."""
    client = _get_client()
    try:
        cmd_jobs_estimate(
            client=client,
            model_slug=model_slug,
            dataset_size_mb=dataset_size_mb,
            tune_type=tune_type,
            epochs=epochs,
            scheduling_mode=scheduling_mode,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@jobs_app.command("cancel")
def jobs_cancel(
    job_id: str = typer.Argument(..., help="Job ID to cancel."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
) -> None:
    """Cancel a queued or running fine-tuning job."""
    client = _get_client()
    try:
        cmd_jobs_cancel(
            client=client,
            job_id=job_id,
            yes=yes,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@jobs_app.command("metrics")
def jobs_metrics(
    job_id: str = typer.Argument(..., help="Job ID."),
) -> None:
    """Show training loss curve and metrics for a job."""
    client = _get_client()
    try:
        cmd_jobs_metrics(
            client=client,
            job_id=job_id,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@jobs_app.command("extend-storage")
def jobs_extend_storage(
    job_id: str = typer.Argument(..., help="Job ID."),
    additional_months: int = typer.Option(1, "--months", help="Number of months to extend."),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the charge-confirmation prompt."
    ),
) -> None:
    """Extend adapter storage retention for a completed job.

    Your card on file is charged immediately. Use --yes to bypass the
    confirmation prompt in CI/scripts.
    """
    client = _get_client()
    try:
        cmd_jobs_extend_storage(
            client=client,
            job_id=job_id,
            additional_months=additional_months,
            yes=yes,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# billing
# ---------------------------------------------------------------------------

@app.command("billing")
def billing() -> None:
    """Show your billing summary."""
    client = _get_client()
    try:
        cmd_billing(client=client, json_output=_state.json_output)
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# datasets sub-commands
# ---------------------------------------------------------------------------

@datasets_app.command("generate")
def datasets_generate(
    task_type: str = typer.Option(..., "--task-type", help="Task type (e.g. chat, completion, qa)."),
    source_material: str = typer.Option(..., "--source", help="Source material text to generate from."),
    num_examples: int = typer.Option(20, "--num-examples", help="Number of examples to generate."),
    model_label: Optional[str] = typer.Option(None, "--model", help="Model label for generation."),
) -> None:
    """Generate a fine-tuning dataset from source material (Easy Mode).

    Example:
        yachay datasets generate \\
            --task-type chat \\
            --source "You are a customer service bot..." \\
            --num-examples 50
    """
    client = _get_client()
    try:
        cmd_datasets_generate(
            client=client,
            task_type=task_type,
            source_material=source_material,
            num_examples=num_examples,
            model_label=model_label,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@datasets_app.command("commit")
def datasets_commit(
    generation_id: str = typer.Argument(..., help="Generation ID from `yachay datasets generate`."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Save examples as JSONL to this file."
    ),
) -> None:
    """Commit a generated dataset and retrieve the full example set."""
    client = _get_client()
    try:
        cmd_datasets_commit(
            client=client,
            generation_id=generation_id,
            output=output,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@datasets_app.command("upload")
def datasets_upload(
    file_path: Path = typer.Argument(..., help="Local JSONL dataset file to upload."),
    model_slug: str = typer.Option(..., "--model", help="Base model slug to fine-tune."),
    model_name: str = typer.Option(..., "--model-name", help="Name for your fine-tuned model."),
    agreed_max_usd: float = typer.Option(..., "--agreed-max-usd", help="Maximum cost (USD)."),
    tune_type: str = typer.Option("lora", "--tune-type", help="Fine-tuning type."),
    epochs: int = typer.Option(3, "--epochs", help="Training epochs."),
    scheduling_mode: str = typer.Option(
        "flex_start",
        "--scheduling-mode",
        help="Scheduling mode: spot, flex_start (default), or on_demand.",
    ),
    task_type: Optional[str] = typer.Option(None, "--task-type", help="Task type override."),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip cost-estimate confirmation prompt."
    ),
) -> None:
    """Upload a local JSONL dataset (BYO) via a signed GCS URL.

    Fetches a cost estimate, displays it, and asks for confirmation before
    charging your card. Validates the file, requests a signed upload URL
    from the backend, then PUTs the file directly to GCS (no Authorization header).
    Use --yes to bypass the confirmation prompt in CI/scripts.
    """
    client = _get_client()
    try:
        cmd_datasets_upload(
            client=client,
            file_path=file_path,
            model_slug=model_slug,
            model_name=model_name,
            agreed_max_usd=agreed_max_usd,
            tune_type=tune_type,
            epochs=epochs,
            scheduling_mode=scheduling_mode,
            task_type=task_type,
            yes=yes,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# infer sub-commands
# ---------------------------------------------------------------------------

@infer_app.command("playground")
def infer_playground(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Prompt text to run."),
    job_id: Optional[str] = typer.Option(
        None, "--job-id", help="Fine-tuned job ID (use this OR --model)."
    ),
    model_slug: Optional[str] = typer.Option(
        None, "--model", help="Base model slug (use this OR --job-id)."
    ),
    system_prompt: Optional[str] = typer.Option(None, "--system", help="System prompt."),
    max_tokens: int = typer.Option(256, "--max-tokens", help="Max tokens to generate."),
    temperature: float = typer.Option(0.7, "--temperature", "-t", help="Sampling temperature."),
    compare_base: bool = typer.Option(
        False, "--compare-base/--no-compare-base",
        help=(
            "Also run the prompt against the base model for comparison. "
            "Opt-in: runs (and bills) a second base-model inference call."
        ),
    ),
) -> None:
    """Run a prompt through the inference playground.

    Provide exactly one of --job-id (fine-tuned adapter) or --model (base model).

    Example:
        yachay infer playground --job-id abc123 --prompt "Hello, world!"
        yachay infer playground --model llama-3.1-8b --prompt "Summarize this:"
    """
    client = _get_client()
    try:
        cmd_infer_playground(
            client=client,
            prompt=prompt,
            job_id=job_id,
            model_slug=model_slug,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            compare_base=compare_base,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# endpoints sub-commands
# ---------------------------------------------------------------------------

@endpoints_app.command("deploy")
def endpoints_deploy(
    job_id: str = typer.Option(..., "--job-id", help="Job ID of the fine-tuned adapter to deploy."),
    display_name: str = typer.Option(..., "--name", help="Display name for the endpoint."),
    idle_timeout_minutes: int = typer.Option(
        15, "--idle-timeout", help="Minutes of inactivity before scaling to zero."
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the billing-consent confirmation prompt."
    ),
) -> None:
    """Deploy a fine-tuned adapter to hosted inference.

    Returns 503 when hosted inference is not yet available (feature flag off).
    """
    client = _get_client()
    try:
        cmd_endpoints_deploy(
            client=client,
            job_id=job_id,
            display_name=display_name,
            idle_timeout_minutes=idle_timeout_minutes,
            yes=yes,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@endpoints_app.command("list")
def endpoints_list(
    limit: int = typer.Option(20, "--limit", help="Max number of endpoints to return."),
    cursor: Optional[str] = typer.Option(
        None, "--cursor", help="Pagination cursor from a previous list response."
    ),
) -> None:
    """List your deployed inference endpoints."""
    client = _get_client()
    try:
        cmd_endpoints_list(
            client=client,
            limit=limit,
            cursor=cursor,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@endpoints_app.command("status")
def endpoints_status(
    endpoint_id: str = typer.Argument(..., help="Endpoint ID."),
) -> None:
    """Show status of a specific inference endpoint."""
    client = _get_client()
    try:
        cmd_endpoints_status(
            client=client,
            endpoint_id=endpoint_id,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@endpoints_app.command("undeploy")
def endpoints_undeploy(
    endpoint_id: str = typer.Argument(..., help="Endpoint ID to stop."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
) -> None:
    """Stop a running inference endpoint."""
    client = _get_client()
    try:
        cmd_endpoints_undeploy(
            client=client,
            endpoint_id=endpoint_id,
            yes=yes,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@endpoints_app.command("api-keys")
def endpoints_api_keys(
    endpoint_id: str = typer.Argument(..., help="Endpoint ID."),
) -> None:
    """Generate an API key for a hosted inference endpoint.

    The raw key is shown ONCE — store it immediately.
    """
    client = _get_client()
    try:
        cmd_endpoints_create_api_key(
            client=client,
            endpoint_id=endpoint_id,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# account sub-commands
# ---------------------------------------------------------------------------

@account_app.command("me")
def account_me() -> None:
    """Show your Yachay account summary."""
    client = _get_client()
    try:
        cmd_account_me(client=client, json_output=_state.json_output)
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@account_app.command("prefs")
def account_prefs(
    job_completion_email: Optional[bool] = typer.Option(
        None, "--job-completion-email/--no-job-completion-email",
        help="Email when a job completes."
    ),
    weekly_billing_email: Optional[bool] = typer.Option(
        None, "--weekly-billing-email/--no-weekly-billing-email",
        help="Weekly billing summary email."
    ),
    product_updates_email: Optional[bool] = typer.Option(
        None, "--product-updates-email/--no-product-updates-email",
        help="Product news and update emails."
    ),
) -> None:
    """Get or update notification preferences.

    With no flags: display current preferences.
    With flags: update only the supplied fields (partial update).

    Example:
        yachay account prefs --job-completion-email --no-weekly-billing-email
    """
    client = _get_client()
    try:
        cmd_account_prefs(
            client=client,
            job_completion_email=job_completion_email,
            weekly_billing_email=weekly_billing_email,
            product_updates_email=product_updates_email,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


@account_app.command("export")
def account_export(
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Save the export JSON to this file."
    ),
) -> None:
    """Download your GDPR data export.

    Pass --output <file.json> to save to disk.
    """
    client = _get_client()
    try:
        cmd_account_export(
            client=client,
            output=output,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# setup-card (top-level)
# ---------------------------------------------------------------------------

@app.command("setup-card")
def setup_card() -> None:
    """Add or update your payment card via Stripe.

    Opens the Stripe Checkout setup page in your browser.
    Falls back to printing the URL if the browser cannot be opened.
    """
    import webbrowser

    client = _get_client()
    try:
        result = client.setup_card()
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
        return
    finally:
        client.close()

    url = result.get("url", "")
    if not url:
        err_console.print("[red]Error:[/red] Server did not return a setup URL.")
        raise typer.Exit(code=1)

    console.print(f"[bold]Opening:[/bold] {url}")
    opened = webbrowser.open(url)
    if not opened:
        console.print(
            "\n[yellow]Could not open browser automatically.[/yellow] "
            "Copy the URL above into your browser."
        )


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------

@app.command("chat")
def chat(
    model: str = typer.Option(..., "--model", "-m", help="Model slug to chat with."),
    prompt: Optional[str] = typer.Option(
        None,
        "--prompt",
        "-p",
        help="Single prompt (one-shot mode). Omit for interactive REPL.",
    ),
    max_tokens: Optional[int] = typer.Option(None, "--max-tokens", help="Max tokens to generate."),
    temperature: Optional[float] = typer.Option(
        None, "--temperature", "-t", help="Sampling temperature (0.0–2.0)."
    ),
) -> None:
    """Chat with a model (one-shot or interactive REPL).

    One-shot:
        yachay chat --model llama-3.1-8b --prompt "Hello!"

    Interactive REPL:
        yachay chat --model llama-3.1-8b
    """
    client = _get_client()
    try:
        cmd_chat(
            client=client,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            json_output=_state.json_output,
        )
    except (AuthError, RateLimitError, APIError) as exc:
        _handle_api_error(exc)
    finally:
        client.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """CLI entry point registered in pyproject.toml."""
    try:
        app()
    except httpx.RequestError as exc:
        # Catch network errors that escaped per-command handlers (e.g. commands
        # that only catch AuthError/RateLimitError/APIError).
        err_console.print(
            f"[red]Network error:[/red] Could not reach the Yachay API. {exc}"
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
