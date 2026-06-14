# Yachay CLI

Developer CLI for Yachay — submit fine-tuning jobs, chat with models, and
manage your billing from the terminal.

## Install

```bash
pip install yachay
```

Then confirm it's working:

```bash
yachay --version
```

## Authentication

### Browser login (recommended)

```bash
yachay login
```

Opens condorbox.ai in your browser. After signing in, credentials are stored
securely in your OS keychain (macOS Keychain, SecretService on Linux,
Windows Credential Locker). Your refresh token is stored in the OS keychain
when one is available. On headless systems without a keychain backend, it falls
back to a mode-0600 file in `~/.config/yachay/` (with a warning).

Check who you're signed in as:

```bash
yachay whoami
# or
yachay auth status
```

Sign out:

```bash
yachay logout
```

### API key (CI / headless)

For CI pipelines or scripts, set the `YACHAY_API_KEY` environment variable:

```bash
export YACHAY_API_KEY=yck_your_key_here
yachay models list
```

Or pass it per-command:

```bash
yachay --api-key yck_your_key_here models list
```

Precedence (highest to lowest): `--api-key` flag > `YACHAY_API_KEY` env >
stored Firebase session.

## Commands

### Global flags

```
yachay [--api-key KEY] [--api-url URL] [--json] [--version] <command>
```

| Flag | Default | Description |
|------|---------|-------------|
| `--api-key` | — | API key or override token |
| `--api-url` | https://api.yachaymodels.com/v1 | Override API base URL |
| `--json` | false | Output raw JSON instead of formatted tables |
| `--version` / `-V` | — | Print version and exit |

### Models

```bash
# List available models
yachay models list
yachay models list --json
```

### Fine-tuning jobs

```bash
# Submit a fine-tuning job
yachay jobs submit \
    --model llama-3.1-8b \
    --model-name my-assistant \
    --dataset train.jsonl \
    --agreed-max-usd 10.00

# List jobs
yachay jobs list
yachay jobs list --status completed --limit 10

# Watch a job until it finishes
yachay jobs status <job_id> --watch

# Download adapter files when complete
yachay jobs download <job_id>
yachay jobs download <job_id> --output ./my-adapter/
```

**`jobs submit` flags:**

| Flag | Required | Description |
|------|----------|-------------|
| `--model` | Yes | Base model slug (e.g. `llama-3.1-8b`) |
| `--model-name` | Yes | Name for your fine-tuned model |
| `--dataset` | Yes | Path to JSONL training file |
| `--agreed-max-usd` | Yes | Spend cap in USD |
| `--tune-type` | No | `lora` (default) |
| `--epochs` | No | Number of epochs (default 3) |
| `--scheduling-mode` | No | `flex` (default) or `on_demand` |
| `--task-type` | No | e.g. `chat`, `completion` |
| `--learning-rate` | No | Override learning rate |
| `--lora-rank` | No | LoRA rank |
| `--warmup-ratio` | No | Warmup ratio (0.0–0.2) |

### Billing

```bash
yachay billing
yachay billing --json
```

### Chat

```bash
# One-shot
yachay chat --model llama-3.1-8b --prompt "Explain gradient descent"

# Interactive REPL
yachay chat --model llama-3.1-8b

# With sampling options
yachay chat --model llama-3.1-8b --prompt "hi" --max-tokens 256 --temperature 0.7

# JSON output (one-shot only)
yachay --json chat --model llama-3.1-8b --prompt "hi"
```

In the REPL, type `exit` or `quit` (or press Ctrl-C / Ctrl-D) to leave.

### Estimate

```bash
yachay jobs estimate --model llama-3.1-8b --dataset-size-mb 10
```

### Cancel

```bash
yachay jobs cancel <job_id>
yachay jobs cancel <job_id> --yes
```

### Datasets

```bash
yachay datasets generate --task-type chat --source "..." --num-examples 50
yachay datasets commit <generation_id> --output dataset.jsonl
yachay datasets upload train.jsonl --model llama-3.1-8b --model-name my-model --agreed-max-usd 10
```

### Endpoints

```bash
yachay endpoints deploy --job-id <id> --name "my-endpoint"
yachay endpoints list
yachay endpoints status <endpoint_id>
yachay endpoints undeploy <endpoint_id>
yachay endpoints api-keys <endpoint_id>
```

### Account

```bash
yachay account me
yachay account prefs --job-completion-email
yachay account export --output my-data.json
```

### Metrics

```bash
yachay jobs metrics <job_id>
```

## Config

Non-secret settings live in `~/.config/yachay/config.json` (mode 0600).
Respects `$XDG_CONFIG_HOME`.

Override the API URL persistently:

```bash
yachay --api-url https://my-private-deployment.example.com/v1 models list
```
