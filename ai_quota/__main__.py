"""CLI entry point for ai-quota."""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ai_quota.config import (
    MIN_SCRAPE_INTERVAL_SEC,
    Config,
    load_config,
)
from ai_quota.panel import format_reset_display

log = logging.getLogger(__name__)

NO_DATA_MSG = "No data yet. Run 'ai-quota daemon' first."


# ------------------------------------------------------------------
# Argument parsing
# ------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-quota",
        description="Self-hosted AI subscription quota monitor.",
    )
    parser.add_argument(
        "--json", action="store_true", dest="json_flag",
        help="Output the full state.json contents.",
    )
    parser.add_argument(
        "--provider", type=str, default=None,
        help="Filter to a single provider (e.g. claude, codex, gemini).",
    )
    parser.add_argument(
        "--account", type=str, default=None,
        help="Filter to a single account (requires --provider).",
    )
    parser.add_argument(
        "--field", type=str, default=None,
        help="Return a single integer for the named window (requires --provider and --account).",
    )
    parser.add_argument(
        "--panel", type=str, choices=["waybar", "polybar", "i3blocks"], default=None,
        help="Output formatted string for a status-bar panel.",
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config.toml (default: ~/.config/ai-quota/config.toml).",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug logging.",
    )

    sub = parser.add_subparsers(dest="command")

    # --- refresh ---
    p_refresh = sub.add_parser(
        "refresh",
        help="Force a scrape (respects min-interval; bypasses provider skip rules).",
    )
    p_refresh.add_argument("--provider", type=str, default=None, dest="refresh_provider")

    # --- status ---
    sub.add_parser("status", help="Show daemon status and last scrape times.")

    # --- daemon ---
    p_daemon = sub.add_parser("daemon", help="Run the daemon in the foreground.")
    p_daemon.add_argument(
        "--no-web", action="store_true", dest="no_web",
        help="Disable the embedded web UI server.",
    )

    # --- report ---
    p_report = sub.add_parser("report", help="Aggregate usage report.")
    p_report.add_argument("--days", type=int, default=7)
    p_report.add_argument("--provider", type=str, default=None, dest="report_provider")
    p_report.add_argument("--account", type=str, default=None, dest="report_account")
    p_report.add_argument(
        "--underused", action="store_true",
        help="Only show accounts whose last window peaked < 30%%.",
    )
    p_report.add_argument(
        "--maxed", action="store_true",
        help="Only show accounts that hit their limit in the period.",
    )

    # --- events ---
    p_events = sub.add_parser("events", help="Chronological event log.")
    p_events.add_argument("--days", type=int, default=7)
    p_events.add_argument(
        "--type", type=str, default=None, dest="event_type",
        choices=["reset", "limit_hit", "threshold_crossed", "underused_window"],
    )
    p_events.add_argument("--provider", type=str, default=None, dest="events_provider")
    p_events.add_argument("--account", type=str, default=None, dest="events_account")

    # --- history ---
    p_history = sub.add_parser("history", help="Raw scrape history for a single window.")
    p_history.add_argument("--provider", type=str, required=True, dest="history_provider")
    p_history.add_argument("--account", type=str, required=True, dest="history_account")
    p_history.add_argument("--window", type=str, required=True, dest="history_window")
    p_history.add_argument("--days", type=int, default=30)

    return parser


# ------------------------------------------------------------------
# State helpers
# ------------------------------------------------------------------

def _read_state_json(config: Config) -> dict[str, Any] | None:
    """Read state.json without opening the SQLite database."""
    path = config.state_json
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)  # type: ignore[no-any-return]
    except (json.JSONDecodeError, OSError):
        return None


def _get_storage(config: Config) -> Any:
    """Lazily import and return a Storage instance."""
    from ai_quota.storage import Storage

    config.state_dir.mkdir(parents=True, exist_ok=True)
    return Storage(db_path=config.db_path, state_json_path=config.state_json)


def _update_state_json(
    storage: Any,
    provider_name: str,
    account_name: str,
    result: Any,
    captured_at: datetime,
) -> None:
    """Merge new scrape data into state.json (shared logic with the scheduler)."""
    from ai_quota.storage import apply_result_to_state

    state = storage.read_state_json() or {}
    apply_result_to_state(
        state, provider_name, account_name, result, captured_at, events=[]
    )
    storage.write_state_json(state)


# ------------------------------------------------------------------
# Default summary
# ------------------------------------------------------------------

def _format_summary_plain(state: dict[str, Any], provider_filter: str | None, account_filter: str | None) -> str:
    """Compact plain-text table: Provider | Account | Window | Usage | Resets."""
    providers: dict[str, Any] = state.get("providers", {})
    if not providers:
        return NO_DATA_MSG

    rows: list[tuple[str, str, str, str, str]] = []
    for pname in sorted(providers):
        if provider_filter and pname != provider_filter:
            continue
        accounts: dict[str, Any] = providers[pname].get("accounts", {})
        for aname in sorted(accounts):
            if account_filter and aname != account_filter:
                continue
            windows: dict[str, Any] = accounts[aname].get("windows", {})
            for wkey in sorted(windows):
                w = windows[wkey]
                pct = w.get("percent_used", "?")
                resets = w.get("resets_at", "") or ""
                if resets:
                    resets = format_reset_display(resets)
                rows.append((pname, aname, w.get("label", wkey), f"{pct}%", resets))

    if not rows:
        return "No matching data."

    headers = ("Provider", "Account", "Window", "Usage", "Resets")
    widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            widths[i] = max(widths[i], len(val))

    def _fmt(vals: tuple[str, ...] | tuple[str, str, str, str, str]) -> str:
        return "  ".join(v.ljust(widths[i]) for i, v in enumerate(vals))

    lines = [_fmt(headers), "  ".join("-" * w for w in widths)]
    for row in rows:
        lines.append(_fmt(row))
    return "\n".join(lines)


def _format_summary_rich(state: dict[str, Any], provider_filter: str | None, account_filter: str | None) -> None:
    """Pretty summary using the ``rich`` library. Prints directly to stdout."""
    from rich.console import Console  # type: ignore[import-untyped]
    from rich.table import Table  # type: ignore[import-untyped]

    console = Console()

    providers: dict[str, Any] = state.get("providers", {})
    if not providers:
        console.print(NO_DATA_MSG)
        return

    table = Table(title="AI Quota", show_lines=False)
    table.add_column("Provider")
    table.add_column("Account")
    table.add_column("Window")
    table.add_column("Usage", justify="right")
    table.add_column("Resets")

    for pname in sorted(providers):
        if provider_filter and pname != provider_filter:
            continue
        accounts: dict[str, Any] = providers[pname].get("accounts", {})
        for aname in sorted(accounts):
            if account_filter and aname != account_filter:
                continue
            windows: dict[str, Any] = accounts[aname].get("windows", {})
            for wkey in sorted(windows):
                w = windows[wkey]
                pct = int(w.get("percent_used", 0))
                resets = w.get("resets_at", "") or ""
                if resets:
                    resets = format_reset_display(resets)

                # Colour the usage cell.
                if pct >= 95:
                    style = "bold red"
                elif pct >= 80:
                    style = "dark_orange"
                elif pct >= 50:
                    style = "yellow"
                else:
                    style = "green"

                table.add_row(
                    pname, aname, w.get("label", wkey),
                    f"[{style}]{pct}%[/{style}]", resets,
                )

    if table.row_count == 0:
        console.print("No matching data.")
        return

    console.print(table)


def _cmd_default(args: argparse.Namespace, config: Config) -> None:
    """Handle the default invocation (no subcommand)."""
    state = _read_state_json(config)

    # --field  (single integer, fast path)
    if args.field is not None:
        if args.provider is None or args.account is None:
            print("error: --field requires both --provider and --account", file=sys.stderr)
            raise SystemExit(1)
        if state is None:
            print("error: no state data", file=sys.stderr)
            raise SystemExit(1)
        pdata = state.get("providers", {}).get(args.provider, {})
        adata = pdata.get("accounts", {}).get(args.account, {})
        wdata = adata.get("windows", {}).get(args.field)
        if wdata is None:
            print("error: window not found", file=sys.stderr)
            raise SystemExit(1)
        print(wdata.get("percent_used", 0))
        return

    # --json
    if args.json_flag:
        if state is None:
            print("{}")
        else:
            print(json.dumps(state, indent=2, sort_keys=True))
        return

    # --panel
    if args.panel is not None:
        from ai_quota.panel import get_panel_output

        if state is None:
            state = {}
        print(get_panel_output(state, args.panel, provider=args.provider))
        return

    # Human-readable summary.
    if state is None:
        print(NO_DATA_MSG)
        return

    try:
        _format_summary_rich(state, args.provider, args.account)
    except ImportError:
        print(_format_summary_plain(state, args.provider, args.account))


# ------------------------------------------------------------------
# Subcommand handlers
# ------------------------------------------------------------------

def _cmd_refresh(args: argparse.Namespace, config: Config) -> None:
    """Force a single scrape, respecting min-interval."""
    from ai_quota.providers.base import Account, ScrapeErr, ScrapeOk, ScrapeSkip
    from ai_quota.scheduler import _make_provider

    storage = _get_storage(config)
    # `ai-quota --provider X refresh` (global flag) and `ai-quota refresh --provider X` both work;
    # the global one used to be ignored, so a "refresh one provider" scraped every provider.
    provider_filter: str | None = args.refresh_provider or args.provider

    targets: list[tuple[str, Any]] = []
    for pname, pcfg in config.providers.items():
        if not pcfg.enabled:
            continue
        if provider_filter and pname != provider_filter:
            continue
        targets.append((pname, pcfg))

    if not targets:
        print("No matching enabled providers found.", file=sys.stderr)
        raise SystemExit(1)

    for pname, pcfg in targets:
        provider = _make_provider(pname, pcfg.accounts)
        if provider is None:
            print(f"  {pname}: failed to load provider", file=sys.stderr)
            continue

        for acfg in pcfg.accounts:
            # Respect min-interval.
            last = storage.get_last_scrape_time(pname, acfg.name)
            if last is not None:
                elapsed = (datetime.now(timezone.utc) - last).total_seconds()
                if elapsed < MIN_SCRAPE_INTERVAL_SEC:
                    remaining = int(MIN_SCRAPE_INTERVAL_SEC - elapsed)
                    print(f"  {pname}/{acfg.name}: skipped (min-interval, {remaining}s remaining)")
                    continue

            account = Account(name=acfg.name, env=acfg.env, extra=acfg.extra)
            print(f"  {pname}/{acfg.name}: scraping...", end="", flush=True)
            # An explicit refresh must really scrape: providers with a "nothing to do this
            # cycle" rule (codex) take force=True to bypass it.
            if "force" in inspect.signature(provider.scrape).parameters:
                result = provider.scrape(account, force=True)
            else:
                result = provider.scrape(account)

            if isinstance(result, ScrapeOk):
                captured_at = datetime.now(timezone.utc)
                storage.record_scrape(pname, acfg.name, result.windows, captured_at)
                storage.record_attempt(
                    provider=pname, account=acfg.name,
                    started_at=captured_at, duration_ms=0, success=True,
                )
                _update_state_json(storage, pname, acfg.name, result, captured_at)
                pcts = ", ".join(f"{w.key}={w.percent_used}%" for w in result.windows)
                print(f" ok [{result.source}] ({pcts})")
            elif isinstance(result, ScrapeSkip):
                # Provider decided nothing needs doing — not an error, no
                # attempt recorded (rule 4 of the codex source decision).
                print(f" skipped ({result.reason})")
            elif isinstance(result, ScrapeErr):
                storage.record_attempt(
                    provider=pname, account=acfg.name,
                    started_at=datetime.now(timezone.utc),
                    duration_ms=0, success=False, error=result.reason,
                )
                print(f" error: {result.reason}")
            else:
                print(" unexpected result type")


def _cmd_status(args: argparse.Namespace, config: Config) -> None:
    """Show daemon status and last scrape times."""
    state = _read_state_json(config)
    if state is None:
        print(NO_DATA_MSG)
        return

    updated = state.get("updated_at", "unknown")
    print(f"Last update: {updated}")
    print()

    providers: dict[str, Any] = state.get("providers", {})
    if not providers:
        print("No provider data.")
        return

    for pname in sorted(providers):
        accounts: dict[str, Any] = providers[pname].get("accounts", {})
        for aname in sorted(accounts):
            acct = accounts[aname]
            last_scrape = acct.get("last_scrape", "never")
            windows = acct.get("windows", {})
            window_count = len(windows)
            last_events = acct.get("last_events", [])

            print(f"{pname}/{aname}:")
            print(f"  last scrape: {last_scrape}")
            print(f"  windows:     {window_count}")
            if last_events:
                for ev in last_events:
                    print(f"  last event:  {ev.get('event_type', '?')} "
                          f"({ev.get('window_key', '?')}) at {ev.get('occurred_at', '?')}")
            print()


def _cmd_daemon(args: argparse.Namespace, config: Config) -> None:
    """Run the daemon in the foreground."""
    from ai_quota.daemon import run_daemon

    run_daemon(config, enable_web=not getattr(args, "no_web", False))


def _cmd_report(args: argparse.Namespace, config: Config) -> None:
    """Aggregate usage report."""
    from ai_quota.reports import format_report_table, generate_report

    storage = _get_storage(config)
    rows = generate_report(
        storage,
        days=args.days,
        provider=args.report_provider,
        account=args.report_account,
    )

    # Apply filters.
    if args.underused:
        rows = [r for r in rows if r.get("underused_count", 0) > 0]
    if args.maxed:
        rows = [r for r in rows if r.get("limit_hit_count", 0) > 0]

    print(format_report_table(rows))


def _cmd_events(args: argparse.Namespace, config: Config) -> None:
    """Chronological event log."""
    from ai_quota.reports import format_events_table, query_events

    storage = _get_storage(config)
    rows = query_events(
        storage,
        days=args.days,
        event_type=args.event_type,
        provider=args.events_provider,
        account=args.events_account,
    )
    print(format_events_table(rows))


def _cmd_history(args: argparse.Namespace, config: Config) -> None:
    """Raw scrape history for a specific window."""
    from ai_quota.reports import format_history_tsv, query_history

    storage = _get_storage(config)
    rows = query_history(
        storage,
        provider=args.history_provider,
        account=args.history_account,
        window_key=args.history_window,
        days=args.days,
    )
    print(format_history_tsv(rows))


# ------------------------------------------------------------------
# Dispatch table
# ------------------------------------------------------------------

_COMMANDS: dict[str | None, Any] = {
    None: _cmd_default,
    "refresh": _cmd_refresh,
    "status": _cmd_status,
    "daemon": _cmd_daemon,
    "report": _cmd_report,
    "events": _cmd_events,
    "history": _cmd_history,
}


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # Logging setup.
    level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # Load config.
    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)

    # Dispatch.
    handler = _COMMANDS.get(args.command, _cmd_default)
    handler(args, config)


if __name__ == "__main__":
    main()
