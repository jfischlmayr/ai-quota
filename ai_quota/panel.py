"""Panel formatters for waybar, polybar, and i3blocks."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

log = logging.getLogger(__name__)


def format_reset_display(iso: str | None) -> str:
    """Render an ISO reset timestamp as a short 'Jul 1, 16:00' label (no seconds)."""
    if not iso:
        return ""
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return iso[:16]  # Fallback: trim to YYYY-MM-DDTHH:MM.
    return f"{dt.strftime('%b')} {dt.day}, {dt:%H:%M}"

# Provider abbreviations for compact display.
_PROVIDER_ABBREV: dict[str, str] = {
    "claude": "C",
    "codex": "X",
    "gemini": "G",
}

# Colour thresholds: (min_pct, hex_colour, css_class).
_COLOUR_BANDS: list[tuple[int, str, str]] = [
    (95, "#ff3333", "critical"),
    (80, "#ff8c00", "warning"),
    (50, "#ffcc00", "caution"),
    (0, "#33cc33", "ok"),
]


def _color_for_percent(pct: int) -> tuple[str, str]:
    """Return (hex_colour, css_class) for a given usage percentage."""
    for threshold, colour, cls in _COLOUR_BANDS:
        if pct >= threshold:
            return colour, cls
    # Fallback (should not be reached).
    return "#33cc33", "ok"


def _highest_percent(account_state: dict[str, Any]) -> int:
    """Return the highest percent_used across all windows in an account."""
    windows: dict[str, Any] = account_state.get("windows", {})
    if not windows:
        return 0
    return max(
        (int(w.get("percent_used", 0)) for w in windows.values()),
        default=0,
    )


def _provider_max_percent(provider_state: dict[str, Any]) -> int:
    """Return the highest percent_used across all accounts for a provider."""
    accounts: dict[str, Any] = provider_state.get("accounts", {})
    if not accounts:
        return 0
    return max(
        (_highest_percent(acct) for acct in accounts.values()),
        default=0,
    )


def _collect_provider_percents(
    state: dict[str, Any], provider: str | None = None
) -> list[tuple[str, int]]:
    """Return a list of (provider_name, max_percent) tuples, optionally filtered."""
    providers: dict[str, Any] = state.get("providers", {})
    if provider is not None:
        if provider in providers:
            return [(provider, _provider_max_percent(providers[provider]))]
        return []
    result: list[tuple[str, int]] = []
    for name in sorted(providers):
        result.append((name, _provider_max_percent(providers[name])))
    return result


def _compact_text(entries: list[tuple[str, int]]) -> str:
    """Build compact text like 'C:42% X:22% G:30%'."""
    parts: list[str] = []
    for name, pct in entries:
        abbrev = _PROVIDER_ABBREV.get(name, name[0].upper())
        parts.append(f"{abbrev}:{pct}%")
    return " ".join(parts)


def _tooltip_text(state: dict[str, Any], provider: str | None = None) -> str:
    """Build a multi-line tooltip with per-window detail."""
    providers: dict[str, Any] = state.get("providers", {})
    lines: list[str] = []

    names = [provider] if provider and provider in providers else sorted(providers)
    for pname in names:
        pstate = providers[pname]
        accounts: dict[str, Any] = pstate.get("accounts", {})
        for aname in sorted(accounts):
            astate = accounts[aname]
            windows: dict[str, Any] = astate.get("windows", {})
            if not windows:
                continue
            header = f"{pname}/{aname}" if len(accounts) > 1 else pname
            lines.append(header)
            for wkey in sorted(windows):
                w = windows[wkey]
                pct = int(w.get("percent_used", 0))
                label = w.get("label", wkey)
                resets = format_reset_display(w.get("resets_at", ""))
                reset_suffix = f" (resets {resets})" if resets else ""
                lines.append(f"  {label}: {pct}%{reset_suffix}")

    return "\n".join(lines) if lines else "no data"


# ------------------------------------------------------------------
# Waybar
# ------------------------------------------------------------------

def format_waybar(state: dict[str, Any], provider: str | None = None) -> str:
    """Pango markup for waybar — returns a JSON object string."""
    entries = _collect_provider_percents(state, provider)
    if not entries:
        return json.dumps({"text": "AQ: --", "tooltip": "no data", "class": "ok"})

    # Build pango-coloured text.
    parts: list[str] = []
    worst_class = "ok"
    worst_pct = 0

    for name, pct in entries:
        colour, cls = _color_for_percent(pct)
        abbrev = _PROVIDER_ABBREV.get(name, name[0].upper())
        parts.append(f'<span color="{colour}">{abbrev}:{pct}%</span>')
        if pct > worst_pct:
            worst_pct = pct
            worst_class = cls

    text = " ".join(parts)
    tooltip = _tooltip_text(state, provider)

    return json.dumps({"text": text, "tooltip": tooltip, "class": worst_class})


# ------------------------------------------------------------------
# Polybar
# ------------------------------------------------------------------

def format_polybar(state: dict[str, Any], provider: str | None = None) -> str:
    """Polybar format string with %{F#colour} tags."""
    entries = _collect_provider_percents(state, provider)
    if not entries:
        return "%{F#888888}AQ: --%{F-}"

    parts: list[str] = []
    for name, pct in entries:
        colour, _cls = _color_for_percent(pct)
        abbrev = _PROVIDER_ABBREV.get(name, name[0].upper())
        parts.append(f"%{{F{colour}}}{abbrev}:{pct}%%{{F-}}")

    return " ".join(parts)


# ------------------------------------------------------------------
# i3blocks
# ------------------------------------------------------------------

def format_i3blocks(state: dict[str, Any], provider: str | None = None) -> str:
    """i3blocks short_text and full_text (newline-separated).

    Line 1 = full_text (shown by default), Line 2 = short_text (shown when bar is narrow).
    Colour is set on line 3 if the protocol supports it.
    """
    entries = _collect_provider_percents(state, provider)
    if not entries:
        return "AQ: --\nAQ: --"

    # Full text: compact representation.
    full_text = _compact_text(entries)

    # Short text: just the worst provider.
    worst_name, worst_pct = max(entries, key=lambda e: e[1])
    worst_abbrev = _PROVIDER_ABBREV.get(worst_name, worst_name[0].upper())
    short_text = f"{worst_abbrev}:{worst_pct}%"

    colour, _cls = _color_for_percent(worst_pct)

    # i3blocks protocol: line 1 = full_text, line 2 = short_text, line 3 = colour.
    return f"{full_text}\n{short_text}\n{colour}"


# ------------------------------------------------------------------
# Dispatcher
# ------------------------------------------------------------------

_FORMATTERS: dict[str, Any] = {
    "waybar": format_waybar,
    "polybar": format_polybar,
    "i3blocks": format_i3blocks,
}


def get_panel_output(state: dict[str, Any], panel_type: str, provider: str | None = None) -> str:
    """Dispatch to the right formatter.

    Parameters
    ----------
    state:
        The parsed contents of state.json.
    panel_type:
        One of ``"waybar"``, ``"polybar"``, or ``"i3blocks"``.
    provider:
        Optional provider name to filter output to a single provider.

    Returns
    -------
    str
        Formatted output suitable for the requested panel.

    Raises
    ------
    ValueError
        If *panel_type* is not recognised.
    """
    formatter = _FORMATTERS.get(panel_type)
    if formatter is None:
        raise ValueError(
            f"Unknown panel type {panel_type!r} — "
            f"expected one of {sorted(_FORMATTERS)}"
        )
    return formatter(state, provider)
