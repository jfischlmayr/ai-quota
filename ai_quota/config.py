"""Configuration loading from TOML."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]

DEFAULT_CONFIG_PATH = Path("~/.config/ai-quota/config.toml").expanduser()
DEFAULT_STATE_DIR = Path("~/.local/state/ai-quota").expanduser()
DEFAULT_DB_PATH = DEFAULT_STATE_DIR / "history.db"
DEFAULT_STATE_JSON = DEFAULT_STATE_DIR / "state.json"
DEFAULT_LOCK_DIR = Path("~/.cache/ai-quota/locks").expanduser()

MIN_SCRAPE_INTERVAL_SEC = 240  # 4 minutes hard floor
DEFAULT_SCRAPE_TIMEOUT = 90
JITTER_RANGE_SEC = 60
DAILY_LAUNCH_CAP = 200
BACKOFF_INTERVAL_MIN = 30


@dataclass
class AccountConfig:
    name: str
    env: dict[str, str] = field(default_factory=dict)
    extra: dict[str, str] = field(default_factory=dict)


@dataclass
class ProviderConfig:
    name: str
    enabled: bool = True
    interval_minutes: int = 5
    accounts: list[AccountConfig] = field(default_factory=list)


@dataclass
class AlertsConfig:
    enabled: bool = True
    notify_command: str = "notify-send -a 'AI Quota' '{title}' '{body}'"
    notify_at_percent: list[int] = field(default_factory=lambda: [80, 95])
    notify_on_reset: bool = False
    notify_on_limit_hit: bool = True
    notify_on_underused_reset: bool = True
    digest_enabled: bool = False
    digest_cron: str = "MON 08:00"
    digest_include_underused: bool = True
    digest_include_maxed: bool = True


@dataclass
class AnalysisConfig:
    underused_threshold: int = 30


@dataclass
class WebConfig:
    enabled: bool = True
    host: str = "127.0.0.1"
    port: int = 7865


@dataclass
class Config:
    log_level: str = "INFO"
    state_dir: Path = field(default_factory=lambda: DEFAULT_STATE_DIR)
    db_path: Path = field(default_factory=lambda: DEFAULT_DB_PATH)
    state_json: Path = field(default_factory=lambda: DEFAULT_STATE_JSON)
    lock_dir: Path = field(default_factory=lambda: DEFAULT_LOCK_DIR)
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    alerts: AlertsConfig = field(default_factory=AlertsConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    web: WebConfig = field(default_factory=WebConfig)


def _expand(p: str) -> str:
    return os.path.expanduser(os.path.expandvars(p))


def _parse_account(provider_name: str, raw: dict) -> AccountConfig:
    name = raw.get("name", "default")
    env: dict[str, str] = {}
    extra: dict[str, str] = {}

    if provider_name == "claude":
        if "config_dir" in raw:
            env["CLAUDE_CONFIG_DIR"] = _expand(raw["config_dir"])
    elif provider_name == "codex":
        if "home" in raw:
            env["CODEX_HOME"] = _expand(raw["home"])
        # Folder codex is started in for this account only; checked before every scrape.
        if "workdir" in raw:
            extra["workdir"] = _expand(raw["workdir"])
    elif provider_name == "gemini":
        if "home" in raw:
            env["GEMINI_CLI_HOME"] = _expand(raw["home"])
        if "plan" in raw:
            extra["plan"] = raw["plan"]

    return AccountConfig(name=name, env=env, extra=extra)


def load_config(path: Path | None = None) -> Config:
    path = path or DEFAULT_CONFIG_PATH
    if not path.exists():
        log.info("No config file at %s, using defaults", path)
        return _default_config()

    with open(path, "rb") as f:
        raw = tomllib.load(f)

    cfg = Config()

    daemon = raw.get("daemon", {})
    cfg.log_level = daemon.get("log_level", "INFO")

    providers_raw = raw.get("providers", {})
    for pname, pconf in providers_raw.items():
        accounts_raw = pconf.get("accounts", [{"name": "default"}])
        accounts = [_parse_account(pname, a) for a in accounts_raw]
        cfg.providers[pname] = ProviderConfig(
            name=pname,
            enabled=pconf.get("enabled", True),
            interval_minutes=pconf.get("interval_minutes", 5),
            accounts=accounts,
        )

    alerts_raw = raw.get("alerts", {})
    cfg.alerts = AlertsConfig(
        enabled=alerts_raw.get("enabled", True),
        notify_command=alerts_raw.get(
            "notify_command",
            "notify-send -a 'AI Quota' '{title}' '{body}'",
        ),
        notify_at_percent=alerts_raw.get("notify_at_percent", [80, 95]),
        notify_on_reset=alerts_raw.get("notify_on_reset", False),
        notify_on_limit_hit=alerts_raw.get("notify_on_limit_hit", True),
        notify_on_underused_reset=alerts_raw.get("notify_on_underused_reset", True),
    )

    digest_raw = alerts_raw.get("digest", {})
    cfg.alerts.digest_enabled = digest_raw.get("enabled", False)
    cfg.alerts.digest_cron = digest_raw.get("cron", "MON 08:00")
    cfg.alerts.digest_include_underused = digest_raw.get("include_underused", True)
    cfg.alerts.digest_include_maxed = digest_raw.get("include_maxed", True)

    analysis_raw = raw.get("analysis", {})
    cfg.analysis = AnalysisConfig(
        underused_threshold=analysis_raw.get("underused_threshold", 30),
    )

    web_raw = raw.get("web", {})
    cfg.web = WebConfig(
        enabled=web_raw.get("enabled", True),
        host=web_raw.get("host", "127.0.0.1"),
        port=web_raw.get("port", 7865),
    )

    return cfg


def _default_config() -> Config:
    return Config(
        providers={
            "claude": ProviderConfig(
                name="claude",
                enabled=True,
                interval_minutes=5,
                accounts=[AccountConfig(name="personal")],
            ),
        },
    )
