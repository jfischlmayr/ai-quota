# ai-quota

Self-hosted, ban-safe Linux desktop panel for monitoring AI subscription quotas across Claude Code, Codex CLI, Gemini CLI, and Antigravity.

Uses the **TUI-scrape pattern**: drives each official CLI in a detached tmux session, reads its rendered status display. Consumes zero quota and never touches unsanctioned endpoints.

## Requirements

- Python 3.11+
- tmux
- One or more of: `claude` (Claude Code CLI), `codex` (Codex CLI), `gemini` (Gemini CLI), `agy` (Antigravity CLI)

No third-party Python packages required for v1.

## Install

```bash
git clone https://github.com/jfischlmayr/ai-quota.git
cd ai-quota
pip install -e .
```

## Quick start

```bash
# 1. Create config (optional — defaults to Claude with personal account)
mkdir -p ~/.config/ai-quota
cat > ~/.config/ai-quota/config.toml << 'EOF'
[daemon]
log_level = "INFO"

[providers.claude]
enabled = true
interval_minutes = 5
accounts = [{ name = "personal", config_dir = "~/.claude" }]
EOF

# 2. Run the daemon in foreground to test
ai-quota daemon

# 3. In another terminal, check the status
ai-quota
ai-quota --json
ai-quota --provider claude --account personal --field session

# 4. View reports
ai-quota report --days 7
ai-quota events --days 7
```

## Running as a systemd service

```bash
mkdir -p ~/.config/systemd/user
cp systemd/ai-quota.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now ai-quota
systemctl --user status ai-quota
journalctl --user -u ai-quota -f
```

## CLI reference

```
ai-quota                                # Human-readable summary
ai-quota --json                         # Full state JSON
ai-quota --provider claude              # Filter to one provider
ai-quota --provider claude --account personal --field session
                                        # Single integer (for panel scripts)
ai-quota --panel waybar                 # Pango markup for waybar
ai-quota --panel polybar                # Polybar format
ai-quota --panel i3blocks               # i3blocks format

ai-quota daemon                         # Run daemon in foreground
ai-quota refresh [--provider X]         # Force a scrape (respects min-interval, bypasses skip rules)
ai-quota status                         # Daemon status and last scrape times

ai-quota report [--days 7] [--provider X] [--account Y]
ai-quota report --underused             # Accounts with peak < 30%
ai-quota report --maxed                 # Accounts that hit limit

ai-quota events [--days 7] [--type reset|limit_hit|threshold_crossed|underused_window]
ai-quota history --provider claude --account personal --window session --days 30
```

## Panel integration

### waybar

In `~/.config/waybar/config`:

```json
"custom/ai-quota": {
    "exec": "ai-quota --panel waybar",
    "return-type": "json",
    "interval": 5
}
```

### polybar

In polybar config:

```ini
[module/ai-quota]
type = custom/script
exec = ai-quota --panel polybar
interval = 5
```

### i3blocks

In `~/.config/i3blocks/config`:

```ini
[ai-quota]
command=ai-quota --panel i3blocks
interval=5
```

## Configuration

Full configuration reference at `~/.config/ai-quota/config.toml`:

```toml
[daemon]
log_level = "INFO"

[providers.claude]
enabled = true
interval_minutes = 5
accounts = [
  { name = "personal", config_dir = "~/.claude" },
  { name = "work",     config_dir = "~/.claude-work" },
]

[providers.codex]
enabled = true
interval_minutes = 10
accounts = [
  { name = "default", home = "~/.codex" },
  # Optional per account: start codex in this folder instead of the daemon's cwd. It must
  # exist, be yours, not be group/world-writable and contain no symlinks; else the scrape fails.
  { name = "work", home = "~/.codex-work", workdir = "~/.config/ai-quota/scrape-workdirs/work" },
]

[providers.gemini]
enabled = false
interval_minutes = 10
accounts = [{ name = "default", plan = "ai-pro" }]

[providers.antigravity]
enabled = true
interval_minutes = 15
accounts = [{ name = "default" }]

# Optional built-in web dashboard (gauges + history charts) served locally.
[web]
enabled = true
host = "127.0.0.1"
port = 7865

[alerts]
enabled = true
notify_command = "notify-send 'AI Quota' '{title}' '{body}'"
notify_at_percent = [80, 95]
notify_on_reset = false
notify_on_limit_hit = true
notify_on_underused_reset = true

[alerts.digest]
enabled = true
cron = "MON 08:00"
include_underused = true
include_maxed = true

[analysis]
underused_threshold = 30
```

## Safety guarantees

This tool is designed to be ban-safe:

- **Never sends messages/prompts** to any CLI — only slash commands and navigation keys
- **Never makes HTTP requests** to provider domains
- **Never reads credential files** — the CLIs handle their own auth
- **Hard 4-minute floor** between scrapes per provider/account
- **Random jitter** on all scrapes to avoid patterns
- **File locking** prevents concurrent scrapes
- **Daily cap** of 200 launches per provider/account
- **Exponential backoff** on parse failures

## Architecture

```
Daemon (polls every 5-10 min)
├── Scheduler (jitter, locking, cap enforcement)
│   ├── Claude provider      (tmux → /usage → parse)
│   ├── Codex provider       (tmux → /status → parse)
│   ├── Gemini provider      (tmux → /stats model → parse)
│   └── Antigravity provider (tmux → /usage → parse)
├── Storage (SQLite history + atomic state.json)
├── Events (reset/limit/threshold detection)
└── Alerts (desktop notifications)

Panel scripts read state.json only (never trigger scrapes)
CLI reads state.json or queries SQLite for reports
Web dashboard (optional) serves gauges + history from state.json/SQLite
```

## Known limitations

- **Codex CLI < 0.116**: The `/status` command may not load usage data without first sending a message. ai-quota will NOT send a message to work around this (that would consume quota). Upgrade your Codex CLI if `/status` shows empty data.
- **Gemini quotas**: Computed from documented daily request limits which may change. Update the plan limits in config if they change.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
